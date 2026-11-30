"""WP4: the kernel reversal test KREV_QC on complete and partial 3x3 windows.

Picks: complete windows -> largest |kernel| >= thr_a_full OR Isolation Forest score >= thr_b_full;
partial windows -> largest |defined kernel| >= thr_a_partial (no Isolation Forest). Each threshold is
the top 0.5 % of that window kind over the whole archive. Sorting (reversal / outburst), the
cross-station check and the codes are the WP3 ones (kernel_qc_flag), with missing cells left out.

Inputs (written by kernel_features.py / kernel_clustering.py):
  data/processed/kernels/kernel_responses_<product>_3x3_partial.nc   (--window 3 --variant partial)
  data/processed/kernels/kernel_models_<product>_3x3.npz             (--window 3, Isolation Forest)
Used by qc_chain.py.
"""
import numpy as np
import pandas as pd

from kernel_qc_flag import (RADIALS, Params, _kth_largest, classify_windows, cross_station, final_code,
                            window_values, windows_to_cells)


def kind_thresholds(maxabs, complete, score, top_frac):
    """Separate top_frac thresholds for complete and partial windows; np.inf if a kind is empty.
    Complete-window thresholds follow kernel_qc_flag.thresholds exactly."""
    maxabs, complete = np.asarray(maxabs), np.asarray(complete, bool)

    def top(x):
        return _kth_largest(x, max(1, int(round(top_frac * len(x))))) if len(x) else np.inf

    full = maxabs[complete]
    thr_b = top(np.asarray(score)[complete]) if score is not None and complete.any() else np.inf
    return {"thr_a_full": top(full), "thr_b_full": thr_b, "thr_a_partial": top(maxabs[~complete])}


def pick(maxabs, complete, score, thr):
    """Complete: A or B; partial: A only (with its own threshold)."""
    maxabs, complete = np.asarray(maxabs), np.asarray(complete, bool)
    a_full = complete & (maxabs >= thr["thr_a_full"])
    b_full = complete & (np.asarray(score) >= thr["thr_b_full"]) if score is not None else np.zeros_like(complete)
    a_part = ~complete & (maxabs >= thr["thr_a_partial"])
    return a_full | b_full | a_part


def flag_rows(product, rows, score, fields, tindex, n, thr, p=Params(), sel=None):
    """Pick, sort, cross-station check and per-cell codes for the given window rows
    (rows['complete'] marks complete windows; sel = bool mask of rows to use, None = all).
    Cells on the rows' time axis."""
    sel = np.ones(len(rows["X"]), bool) if sel is None else np.asarray(sel, bool)
    with np.errstate(invalid="ignore"):
        maxabs = np.nanmax(np.abs(rows["X"]), axis=1) if len(rows["X"]) else np.zeros(0)
    comp = np.asarray(rows["complete"], bool)
    picked = sel & pick(maxabs, comp, score, thr)
    idx = np.nonzero(picked)[0]
    chans = ["u", "v"] if product == "total" else ["rdva"]
    others = RADIALS if product == "total" else [s for s in RADIALS if s != product]
    t_idx, wi, wj = rows["t_idx"], rows["wi"].astype(np.int64), rows["wj"].astype(np.int64)
    V = window_values(fields[product], chans, t_idx[idx], wi[idx], wj[idx], n=n)
    rev = classify_windows(V, p.s_min(product), p.theta, p.dv_min)
    recs = []
    for k, i in enumerate(idx):
        st = (cross_station(others, rows["times"][t_idx[i]], int(wi[i]), int(wj[i]), fields, tindex, p, n)
              if rev[k] else {})
        code, feat, src, verdict = final_code(product, bool(rev[k]), st)
        recs.append({"t_idx": int(t_idx[i]), "wi": int(wi[i]), "wj": int(wj[i]), "complete": bool(comp[i]),
                     "max_abs_kernel": float(maxabs[i]), "cls": "reversal" if rev[k] else "outburst",
                     "verdict": verdict, "code": code, "feature": feat, "src": src})
    table = pd.DataFrame(recs, columns=["t_idx", "wi", "wj", "complete", "max_abs_kernel", "cls", "verdict",
                                        "code", "feature", "src"])
    T = len(rows["times"])
    ny, nx = fields[product][chans[0]].shape[1:]
    usable = np.isfinite(fields[product][chans[0]])
    used = np.nonzero(sel)[0]
    cells = windows_to_cells((T, ny, nx), (t_idx[used], wi[used], wj[used]),
                             (t_idx[idx], wi[idx], wj[idx], table["code"].to_numpy(np.int64),
                              table["feature"].to_numpy(bool), table["src"].to_numpy(np.int64)),
                             n=n, usable=usable)
    return {"cells": cells, "table": table,
            "n_windows": {"full": int((sel & comp).sum()), "partial": int((sel & ~comp).sum())}}


def rows_3x3_partial(product):
    """All 3x3 windows (complete and partial) of one product, with a 'complete' marker."""
    from kernel_clustering import load_feature_rows
    return load_feature_rows(product, 3, "partial")


def score_3x3(product, rows):
    """WP3 3x3 Isolation Forest scores, aligned to the complete rows (NaN for partial rows)."""
    from kernel_clustering import load_models
    m = load_models(product, 3)
    comp = rows["complete"]
    assert np.array_equal(m["t_idx"], rows["t_idx"][comp]) and np.array_equal(m["wi"], rows["wi"][comp]) \
        and np.array_equal(m["wj"], rows["wj"][comp]), f"{product}: IF rows do not match the complete windows"
    score = np.full(len(comp), np.nan, np.float32)
    score[comp] = m["score"]
    return score
