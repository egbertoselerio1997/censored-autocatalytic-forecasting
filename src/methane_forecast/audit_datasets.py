# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "pandas>=2.2,<4", "openpyxl>=3.1,<4", "requests>=2.31,<3", "truststore>=0.9,<1"]
# ///
"""Acquire public sources and build a lab-separated, schedule-defined forecast cohort."""

import hashlib
import re
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
import truststore
from openpyxl import load_workbook

OUT = Path(__file__).resolve().parents[2] / "data"
REV = "55715f3be465802ded0b35ebb34ea5e0525107fe"
BASE = f"https://raw.githubusercontent.com/sashahafner/BMP-kinetics-paper-2022/{REV}/data/"
HASHES = {
    "tests.csv": "875b4d0a3891ab92035a6aa2126badd89bb691e660b5c950a929931ea5664fc1",
    "bottles.csv": "2f08800e8daddd2f741299711da6ce0e4e6966d2fe0af22e9c8ef29923be3beb",
    "biogas.csv": "1eff4624ac4bd26962d3d586590c3175d7ae2d1886c56db7d39925a321d88c92",
}
PONZELLI = "https://zenodo.org/api/records/6980082/files/BMP%20assays.xlsx/content"
SZAJA = "https://zenodo.org/api/records/14917352/files/process%20performance.xlsx/content"
POLYMER = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12484357/supplementaryFiles"


def fetch(url):
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    return response.content


def verified(blob, digest):
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Source SHA-256 does not match {digest}")
    return BytesIO(blob)


def qualify(readings):
    """Choose one actual target per bottle using times only, breaking ties toward the earlier reading."""
    times = readings[["bottle", "day"]]
    if (times.isna().any().any() or times.duplicated().any() or
            not np.isfinite(times.day).all() or (times.day < 0).any()):
        raise ValueError("Invalid or duplicate bottle/time keys")
    prefix = times[times.day.between(0, 7, inclusive="right")].groupby("bottle").day
    counts = prefix.agg(n_positive_prefix="size", anchor_day="max")
    window = times[times.day.between(13, 15)].copy()
    target = (window.assign(distance=(window.day - 14).abs())
              .sort_values(["distance", "day"]).drop_duplicates("bottle").set_index("bottle"))
    joined = counts.join(target.day.rename("target_day"), how="inner")
    return joined[(joined.n_positive_prefix >= 3) & (joined.anchor_day >= 5)]


def archive(partition="development"):
    def load(name, cols, **kwargs):
        blob = verified(fetch(BASE + name), HASHES[name])
        return pd.read_csv(blob, usecols=cols, **kwargs).rename(columns={
            "bottle.id": "bottle", "test.id": "test_id", "lab.id": "lab", "time.d": "day"})

    # Test 116 has conflicting formal test numbers but one study, lab and physical test ID.
    tests = load("tests.csv", ["study", "lab.id", "test.id", "method.biogas", "method.comp"]).drop_duplicates()
    bottles = load("bottles.csv", ["test.id", "bottle.id", "substrate"])
    ids = bottles.merge(tests, how="left", on="test_id", validate="many_to_one")
    vols = load("biogas.csv", ["bottle.id", "time.d", "cvCH4"], dtype={"cvCH4": "string"})
    if (ids[["study", "lab", "test_id", "substrate", "bottle"]].isna().any().any()
            or not vols.bottle.isin(ids.bottle).all()):
        raise ValueError("Unmapped experimental units")
    if vols.cvCH4.isna().any():
        raise ValueError("Missing reported gross volumes in the pinned source")
    cohort = ids[ids.substrate != "BK"].merge(qualify(vols), on="bottle", validate="one_to_one")
    # A single assignment spans both studies, all substrates, tests and replicate bottles.
    order = sorted(cohort.lab.unique(), key=lambda lab: hashlib.sha256(
        f"bmp-day7-day14-lab-v1:{lab}".encode("ascii")).digest())
    if len(order) <= 12:
        raise ValueError("Too few eligible laboratories for the reserved partition")
    cohort["partition"] = np.where(cohort.lab.isin(order[:12]), "reserved", "development")
    dev = vols.merge(cohort.loc[cohort.partition == partition, ["bottle", "target_day"]],
                     on="bottle", validate="many_to_one")
    dev = dev[(dev.day <= 7) | (dev.day == dev.target_day)].copy()
    dev["gross_methane_ml"] = pd.to_numeric(dev.pop("cvCH4"), errors="raise")
    if not np.isfinite(dev.gross_methane_ml).all():
        raise ValueError("Nonfinite methane volume")
    dev["role"] = np.where(dev.day <= 7, "prefix", "target")
    return cohort.sort_values("bottle"), dev.drop(columns="target_day").sort_values(["bottle", "day"])


def independent_schedule():
    book = load_workbook(verified(fetch(PONZELLI),
        "41c011c3ad9035c84f094a5bbba0e09d2151ae4fc2e033992c59f458e4baab3d"),
        read_only=True, data_only=True)
    rows = list(book["Calculation"].values)
    book.close()
    occasions = []
    for i in range(0, 169, 21):
        group = rows[i][0]
        if group == "BLANK":
            continue
        for col in (0, 7, 14):
            hdr = rows[i + 1][col:col+7]
            if hdr[0:2] != ("Bottle ID", "Time (hr)") or hdr[4] != "Cumulative CH4 (mL)":
                raise ValueError(f"Unexpected calculation header in group {group}")
            for row in rows[i+2:i+21]:
                hour = row[col+1]
                if isinstance(hour, (int, float)) and hour >= 0 and isinstance(row[col+4], (int, float)):
                    occasions.append((group, str(row[col]), hour / 24))
    times = pd.DataFrame(occasions, columns=["condition", "bottle", "day"])
    return times[["condition", "bottle"]].drop_duplicates().merge(
        qualify(times), on="bottle", validate="one_to_one").sort_values(["condition", "bottle"])


def sludge_schedule():
    book = load_workbook(verified(fetch(SZAJA),
        "c79404ee42d9e7ff9a8f68584e71a01f28c84aedd5dbe78deaaf2d09e650041b"),
        read_only=True, data_only=True)
    rows = list(book["biogas methane productions"].values)
    book.close()
    if "cumulative methane production ml/gVS, average values" != rows[1][12]:
        raise ValueError("Expected condition-mean methane rather than biogas or fitted curves")
    times = [(label, row[10]) for j, label in enumerate(rows[2][11:18], start=11)
             for row in rows[3:26] if isinstance(row[10], (int, float))
             and isinstance(row[j], (int, float))]
    return qualify(pd.DataFrame(times, columns=["bottle", "day"])).rename_axis("condition").reset_index()


def polymer_coverage():
    with ZipFile(BytesIO(fetch(POLYMER))) as package:
        doc = verified(package.read("10532_2025_10186_MOESM1_ESM.docx"),
                       "090de80447adaa1ea509e2287894c190f7a2954d64e1eb8fc4d682afcdc16f7d")
    with ZipFile(doc) as word:
        root = ET.fromstring(word.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    counts = []
    for deg, table in zip((37, 55), root.findall(".//w:tbl", ns)[:2], strict=True):
        rows = [["".join(t.text or "" for t in cell.findall(".//w:t", ns)).strip()
                 for cell in row.findall("w:tc", ns)] for row in table.findall("w:tr", ns)]
        if rows[0] != ["Days", "", "PLA", "PP", "PE"] or rows[1][1] != "Blank":
            raise ValueError("Unexpected polymer table headings")
        for j, column in enumerate(zip(*rows[2:], strict=True)):
            if j < 2:
                continue
            days = [float(row[0]) for row, text in zip(rows[2:], column, strict=True)
                    if re.search(r"\d", text)]
            counts.append((deg, rows[0][2 + (j-2)//3], rows[1][j], len(days), min(days), max(days)))
    return pd.DataFrame(counts, columns=["temperature_c", "polymer_feed", "source_isr_label",
                                         "tabulated_days", "first_day", "last_day"])


def main():
    truststore.inject_into_ssl()
    cohort, dev = archive()
    external = independent_schedule()
    sludge = sludge_schedule()
    polymer = polymer_coverage()
    notice = verified(fetch(BASE.rsplit("data/", 1)[0] + "LICENSE"),
                      "22ad498c9029c473e40bb6fae8c38ac778957b8bf0c8f100e94c9b7f0ec84920")
    OUT.mkdir(exist_ok=True)
    for name, frame in (("archive_cohort", cohort), ("development_readings", dev),
                        ("external_schedule", external), ("sludge_schedule", sludge),
                        ("polymer_coverage", polymer)):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "Hafner-LICENSE.txt").write_bytes(notice.getvalue())
    for partition, g in cohort.groupby("partition"):
        print(f"{partition}: {g.lab.nunique()} labs, {g.test_id.nunique()} tests, "
              f"{len(g.drop_duplicates(['test_id', 'substrate']))} test/substrate groups, {len(g)} bottles")
    print(f"External schedule: {external.condition.nunique()} conditions, {len(external)} bottles")
    print(f"Sewage-sludge schedule: {len(sludge)} condition means")
    print(f"Polymer-feed supplement: {len(polymer)} treatment summaries")


if __name__ == "__main__":
    main()
