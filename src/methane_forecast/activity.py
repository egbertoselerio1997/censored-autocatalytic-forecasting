"""Activity-adjusted odds continuation for cumulative batch processes. No test labels required."""
import numpy as np
from methane_forecast import odds


def forecast(theta, plateau, prefix, first_order, *, activity=.5, acceleration=.75, guard=True):
    """Use a gross first-order fit outside the domain of the two net log odds.

    The inputs first_order are normalized increments from benchmark.kinetic.
    activity scales the recent net cell in the reserve, acceleration multiplies
    the fitted trend exponent only for increases in the local log-odds rate.
    """
    if activity < 0 or not 0 <= acceleration <= 1:
        raise ValueError("Invalid activity or acceleration coefficient")
    p = prefix
    lc, lb, lf, trend, ls = np.clip(theta, odds.LOWER, odds.UPPER)
    u = p.z + np.exp(lc)
    valid = u > p.c1 + p.c2
    if not guard:  # Diagnostic only: use numerical clipping outside the domain.
        valid = np.ones_like(valid)
    pred = np.asarray(first_order, dtype=float).copy()
    if pred.shape != u.shape:
        raise ValueError("One first-order forecast required per bottle")
    r = odds.censored_median(plateau[p.sub[valid]], p.z[valid], np.exp(ls)) - p.z[valid]
    r = np.hypot(r, activity * p.c2[valid])
    args = (r, u[valid], p.c2[valid], p.c1[valid], p.h[valid], p.cell[valid])
    # The continuation is monotone in the projected rate. Taking the smaller
    # forecast damps only acceleration, preserving the original deceleration.
    sub = np.minimum(odds.continuation(*args, trend, np.exp(lf)),
                     odds.continuation(*args, acceleration*trend, np.exp(lf)))
    blank = odds.continuation(np.exp(lb)*p.b100[valid], np.full(valid.sum(), np.inf),
                              p.e2[valid], p.e1[valid], p.h[valid], p.cell[valid])
    pred[valid] = np.maximum(0., (sub + p.isr[valid]*blank) / p.q[valid])
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError("Nonfinite or negative prediction")
    return pred
