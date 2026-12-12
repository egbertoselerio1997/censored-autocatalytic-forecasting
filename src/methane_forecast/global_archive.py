"""Select compatible later-campaign assays without parsing held methane readings."""

import csv
from io import TextIOWrapper

import numpy as np
import pandas as pd
import truststore

from .audit_datasets import fetch, qualify, verified
from .benchmark import features, kinetic

REV = "a4e3dc1a6fdadc3339dc3b49271d7790e5c51c93"
BASE = f"https://raw.githubusercontent.com/AU-BCE-EE/Hafner-2026-IL-BMP/{REV}/data/"
SETUP_SHA = "3f7010b02ec4192d0e378a6cff7ba5959eb9d80b37b928c0a75b1524257d5b30"
GAS_SHA = "aa6617590a2004b877b5fc40dc13d04eb683ff052f502457a2b42933b16a3de6"
FEEDS = {"Cellulose": "CEL", "Wheat straw": "SD"}
UNITS = ["bottle_id", "test", "lab_id", "set", "file_id"]


def source():
    truststore.inject_into_ssl()
    setup = pd.read_csv(verified(fetch(BASE + "setup.csv"), SETUP_SHA))
    blob = fetch(BASE + "biogas.csv")
    return setup, blob


def schedule(setup, blob, group="E"):
    timing = pd.read_csv(verified(blob, GAS_SHA), usecols=[*UNITS, "time_d"])
    units = timing[UNITS].drop_duplicates()
    if (setup.bottle_id.duplicated().any() or setup[UNITS].isna().any().any()
            or len(units.merge(setup[UNITS], on=UNITS, validate="one_to_one")) != len(units)):
        raise ValueError("Gas observations must identify one matching bottle, round and submission")
    eligible = qualify(timing.rename(columns={"bottle_id": "bottle", "time_d": "day"}))
    roster = setup.merge(eligible, left_on="bottle_id", right_index=True, validate="one_to_one")
    roster = roster[roster.lab_id.str.startswith(group) & roster.substrate.isin(FEEDS)]
    if group == "E" and (len(roster), roster.lab_id.nunique(), roster.groupby(["lab_id", "test"]).ngroups) != (183, 23, 39):
        raise ValueError("The declared transfer cohort changed")
    return roster.sort_values("bottle_id"), timing


def readings(blob, allowed):
    """Parse a methane field only after the corresponding bottle and time are allowed."""
    result = []
    with TextIOWrapper(verified(blob, GAS_SHA), encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            bottle, day = int(row["bottle_id"]), float(row["time_d"])
            if allowed(bottle, day):
                raw = row["cvCH4"].strip()
                if raw not in ("", "NA", "NaN"):
                    v = float(raw)
                    if not np.isfinite(v):
                        raise ValueError(f"Nonfinite reported methane for bottle {bottle} on day {day}")
                    result.append((bottle, day, v))
    return pd.DataFrame(result, columns=["bottle", "day", "volume"])


def load_prefixes(setup, blob, group="E"):
    cohort, _ = schedule(setup, blob, group)
    # Separate files can represent different test setups; never borrow their blanks.
    key = ["lab_id", "test", "set", "file_id"]
    blanks = setup.loc[setup.substrate == "Blank"].merge(
        cohort[key].drop_duplicates(), on=key, validate="many_to_one")
    limits = cohort.set_index("bottle_id").anchor_day.to_dict()
    limits.update(blanks.merge(cohort.groupby(key).anchor_day.max(), on=key,
                              validate="many_to_one").set_index("bottle_id").anchor_day.to_dict())
    data = readings(blob, lambda b, t: t <= limits.get(b, -1))
    curves = {b: g.sort_values("day")[["day", "volume"]].to_numpy() for b, g in data.groupby("bottle")}
    blank_library = {
        k: tuple((r.bottle_id, r.mass_inoc*r.c_vs_inoc) for r in g.itertuples())
        for k, g in blanks.groupby(key)
    }
    rows, omissions = [], []
    for r in cohort.itertuples():
        curve = curves.get(r.bottle_id, np.empty((0, 2)))
        if not len(curve) or curve[-1, 0] != r.anchor_day or (curve[:, 0] > 0).sum() < 3:
            omissions.append((r.bottle_id, r.lab_id, r.test, FEEDS[r.substrate], "missing prefix"))
            continue
        a, A = curve[-1]
        if A <= 0:
            omissions.append((r.bottle_id, r.lab_id, r.test, FEEDS[r.substrate], "nonpositive anchor"))
            continue
        t, v = curve.T
        carried = t[0] != 0
        if carried:
            t, v = np.r_[0., t], np.r_[v[0], v]
        S, I = r.mass_sub*r.c_vs_sub_m, r.mass_inoc*r.c_vs_inoc
        if not np.isfinite([S, I]).all() or min(S, I) <= 0:
            raise ValueError("Transfer requires positive reported feed and inoculum VS")
        cells = []
        for b, I_b in blank_library.get((r.lab_id, r.test, r.set, r.file_id), ()):
            if b not in curves:
                continue
            t_b, v_b = curves[b].T
            valid = t_b <= a
            t_b, v_b = t_b[valid], v_b[valid]
            if len(t_b) >= 2 and t_b[0] <= a/2 <= t_b[-1]:
                if not np.isfinite(I_b) or I_b <= 0:
                    raise ValueError("An eligible blank must have positive inoculum VS")
                cells.append(np.interp(a*np.array([.5, .75, 1.]), t_b, v_b)/I_b)
        b50, b75, b100 = np.median(cells, axis=0) if cells else np.zeros(3)
        rows.append(dict(bottle=r.bottle_id, lab=r.lab_id, study=r.test, test_id=r.test, file_id=r.file_id,
                         substrate=FEEDS[r.substrate], anchor=A, target_day=r.target_day, feed_gvs=S,
                         inoc_gvs=I, n_blank=len(cells), b50=b50, b75=b75, b100=b100,
                         carried_origin=carried, logistic=kinetic(t, v, r.target_day, "logistic"),
                         **features(t, v, r.target_day)))
    if not rows:
        raise ValueError("No compatible observed prefixes")
    omitted = pd.DataFrame(omissions, columns=["bottle", "lab", "study", "substrate", "reason"])
    return pd.DataFrame(rows), omitted


def observed_targets(blob, locked):
    at = locked.set_index("bottle").target_day.to_dict()
    return readings(blob, lambda b, t: b in at and t == at[b])
