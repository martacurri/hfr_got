"""WP4 Task 1: integrated QC chain (EU HFR Node tests + kernel test KREV_QC).

Order of the chain (flag only - no value is ever changed or removed):
  1. EU HFR Node tests, taken as delivered in the archive (QCflag + per-test *_QC; WP2).
  2. KREV_QC (WP3 kernel reversal test, final WP3 settings) on EU-good cells only (QCflag 1/2),
     on complete and partial 3x3 windows (krev_qc.py). Cells it cannot test get 0 "not tested".
  3. QCflag_combined = worst of QCflag and KREV_QC 3/4 (KREV 0/1 never change the EU verdict).

Output (file A): a copy of the unified archive with KREV_QC, KOUT_FLAG, KREV_SRC (Total only) and
QCflag_combined added.
Run: python scripts/qc_chain.py --product total|auri|pira|tri1|izol|radials
"""
import os
from pathlib import Path

import numpy as np
import xarray as xr

EU_GOOD = (1, 2)

_PARTIAL = '0 = not tested: no data, EU-bad, or not inside any 3x3 window that has at least one EU-good cell in each half of a kernel. Partial windows are used: each half of a kernel is averaged over its EU-good cells only (missing cells get zero weight); complete windows are flagged as in WP3 (largest kernel or Isolation Forest score in the top 0.5 %), partial windows by the largest kernel only, with their own top-0.5 % threshold. '
KREV_BAD = (3, 4)

NEW_DTYPES = {"KREV_QC": "uint8", "KOUT_FLAG": "uint8", "KREV_SRC": "uint8", "QCflag_combined": "float32"}

_EU_FLAG_MEANINGS = ("no_qc_performed good_data probably_good_data bad_data_that_are_potentially_correctable "
                     "bad_data value_changed value_below_detection nominal_value interpolated_value missing_value")

VAR_ATTRS = {
    "KREV_QC": {
        "long_name": "Kernel reversal quality flag",
        "units": "1",
        "flag_values": np.array([0, 1, 3, 4], dtype=np.uint8),
        "flag_meanings": "not_tested good_data probably_bad_data bad_data",
        "comment": ("Kernel reversal test (WP3, 3x3 half-split kernels + Isolation Forest, "
                    "whole-archive thresholds). Runs after the EU HFR Node tests on EU-good cells only "
                    "(QCflag 1/2). " + _PARTIAL + "For Total, flagged reversals are always 4. "
                    "Parameters: see global attribute qc_chain_krev_params."),
    },
    "KOUT_FLAG": {
        "long_name": "Kernel outburst / confirmed feature indicator",
        "units": "1",
        "flag_values": np.array([0, 1], dtype=np.uint8),
        "flag_meanings": "no yes",
        "comment": ("Experimental, informational, not a quality verdict: 1 = the cell is in a window picked "
                    "by the kernel test that was classified as an outburst or as a confirmed-real reversal (radials: "
                    "the same jump is seen by >= 2 other stations). These values are NOT removed: they "
                    "stay good in QCflag_combined and are kept in the clean file B and the climatology. "
                    "The user decides whether to use, mark or exclude them. KOUT_FLAG does not change "
                    "KREV_QC: a cell can also carry KREV_QC 4 if it lies in an overlapping reversal "
                    "window (then it is bad and removed in B)."),
        "suggested_plot_colour": "green (#2ca02c)",
    },
    "KREV_SRC": {
        "long_name": "Radial stations showing the kernel reversal",
        "units": "1",
        "flag_masks": np.array([1, 2, 4, 8], dtype=np.uint8),
        "flag_meanings": "AURI PIRA TRI1 IZOL",
        "comment": ("Total only. Bit mask of the radial stations whose own data show a jump at the same time "
                    "and place as a Total reversal (KREV_QC 4); 0 = none or not flagged."),
    },
    "QCflag_combined": {
        "long_name": "Overall quality flag including the kernel test",
        "units": "1",
        "conventions": "EuroGOOS European HFR Node flag scale",
        "flag_values": np.arange(10, dtype=np.int8),
        "flag_meanings": _EU_FLAG_MEANINGS,
        "valid_min": np.int8(0),
        "valid_max": np.int8(9),
        "comment": ("Combination of the EU HFR Node overall flag and KREV_QC: NaN where there is no data; "
                    "otherwise max(QCflag, KREV_QC) where KREV_QC is 3 or 4, else QCflag. KREV_QC 0 "
                    "(not tested) and 1 never change the EU verdict. QCflag itself is left unchanged."),
    },
}


_RADIAL_KREV_COMMENT = (
    "Kernel reversal test (WP3, 3x3 half-split kernels + Isolation Forest, whole-archive "
    "thresholds). Runs after the EU HFR Node tests on EU-good cells only (QCflag 1/2); scans failing "
    "RDCT_QC are EU-bad and therefore never tested. " + _PARTIAL + "Reversals are checked against the other "
    "radial stations at the same time: >= 2 other stations show a jump -> confirmed real feature (1, "
    "KOUT_FLAG 1); exactly one other station shows a jump, or no other station has data -> 3; no other "
    "station shows a jump and at least one other station is smooth -> 4. "
    "Parameters: see global attribute qc_chain_krev_params.")
_IZOL_NOTE = (" IZOL: time steps before 2023-03-01 (test period, not in the WP3 kernel models) are not tested "
              "(KREV_QC 0).")


def chain_var_names(product):
    """KREV variables written by the chain: KREV_SRC (radial sources) only exists for Total."""
    return ("KREV_QC", "KOUT_FLAG", "KREV_SRC") if product == "total" else ("KREV_QC", "KOUT_FLAG")


def var_attrs(product):
    """Variable attributes per product (Total = VAR_ATTRS unchanged)."""
    if product == "total":
        return VAR_ATTRS
    out = {k: dict(v) for k, v in VAR_ATTRS.items() if k != "KREV_SRC"}
    out["KREV_QC"]["comment"] = _RADIAL_KREV_COMMENT + (_IZOL_NOTE if product == "izol" else "")
    return out


def align_to_file_times(krev_times, file_times, cells):
    """Place each (T_krev, lat, lon) array on the file's time axis; file times without a KREV
    result get 0 (not tested). KREV times must be increasing and all present in the file."""
    kt = np.asarray(krev_times, dtype="datetime64[ns]")
    ft = np.asarray(file_times, dtype="datetime64[ns]")
    if len(kt) > 1 and not np.all(kt[1:] > kt[:-1]):
        raise ValueError("KREV times are not strictly increasing")
    pos = np.searchsorted(ft, kt)
    if len(kt) and (pos.max() >= len(ft) or not np.array_equal(ft[np.minimum(pos, len(ft) - 1)], kt)):
        raise ValueError("some KREV times are not in the file's time axis")
    out = {}
    for name, arr in cells.items():
        a = np.asarray(arr)
        full = np.zeros((len(ft),) + a.shape[1:], dtype=a.dtype)
        full[pos] = a
        out[name] = full
    return out


def combine_flags(qcflag, krev):
    """QCflag_combined: NaN where QCflag is NaN; KREV 3/4 can only make the EU verdict worse."""
    qc = np.asarray(qcflag, dtype=np.float32)
    k = np.asarray(krev)
    bad = np.isin(k, KREV_BAD) & np.isfinite(qc)
    return np.where(bad, np.fmax(qc, k.astype(np.float32)), qc).astype(np.float32)


def check_krev_consistency(qcflag, krev):
    """KREV only tests EU-good cells: anything else must be 0 (not tested)."""
    qc = np.asarray(qcflag)
    k = np.asarray(krev)
    wrong = ~np.isin(qc, EU_GOOD) & (k != 0)
    if wrong.any():
        raise ValueError(f"{int(wrong.sum())} cells without EU-good data have KREV_QC != 0")


def write_chain_file(src, out, cells, global_attrs, product="total"):
    """Copy the archive `src` to `out` unchanged and add the chain_var_names(product) arrays (each
    (time, lat, lon) on src's time axis) + QCflag_combined, on QCflag's (time, depth, lat, lon)
    grid. `global_attrs` are added with the prefix qc_chain_. Written to <out>.tmp, then renamed."""
    src, out = Path(src), Path(out)
    if src.resolve() == out.resolve():
        raise ValueError(f"refusing to overwrite the source archive {src}")
    tmp = out.with_name(out.name + ".tmp")
    with xr.open_dataset(src) as ds:
        qc_da = ds["QCflag"]
        dims = qc_da.dims
        want = tuple(ds.sizes[d] for d in dims if d != "depth")
        names = chain_var_names(product)
        attrs_of = var_attrs(product)
        for name in names:
            if cells[name].shape != want:
                raise ValueError(f"{name} has shape {cells[name].shape}, expected {want} (time, lat, lon)")
        axis = dims.index("depth")
        new = {name: np.expand_dims(np.asarray(cells[name], dtype=NEW_DTYPES[name]), axis)
               for name in names}
        qc = qc_da.values
        check_krev_consistency(qc, new["KREV_QC"])
        new["QCflag_combined"] = combine_flags(qc, new["KREV_QC"])
        out_ds = ds.copy()
        encoding = {}
        for name, arr in new.items():
            out_ds[name] = xr.DataArray(arr, dims=dims, attrs=attrs_of[name])
            fill = np.float32(np.nan) if arr.dtype.kind == "f" else None
            encoding[name] = {"dtype": NEW_DTYPES[name], "zlib": True, "complevel": 4, "_FillValue": fill}
        from delivery_attrs import fix_global_attrs
        import datetime
        run_date = global_attrs.get("run_date") or datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        out_ds.attrs = fix_global_attrs(out_ds.attrs, ds["time"].values, "qc", product,
                                        "qc_chain.py: EU flags + KREV_QC + QCflag_combined added (flag only)",
                                        run_date)
        out_ds.attrs.update({f"qc_chain_{k}": v for k, v in global_attrs.items()})
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            out_ds.to_netcdf(tmp, encoding=encoding)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, out)
    except PermissionError as e:
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"cannot replace {out}: it is probably open in another program "
                              f"(ncview, Python, ...). Close it and run again.") from e


_PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
RADIAL_DIR = _PROCESSED / "radials"
RADIALS = ("auri", "pira", "tri1", "izol")
DEFAULT_OUT = {"total": _PROCESSED / "total" / "hfr_nadr_total_2021_present_qc.nc"}
DEFAULT_OUT.update({s: RADIAL_DIR / s.upper() / f"hfr_nadr_{s}_2021_present_qc.nc" for s in RADIALS})
PARAMS_PATH = Path(__file__).resolve().parent.parent / "kernel_qc_params.json"  # final WP3 parameters
EXPECTED_FLAGGED_FIELDS = {"total": 5834}  # Total fields with >= 1 flagged cell, as in the WP4 report


def _git_commit():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def krev_partial(product, inp, p):
    """KREV_QC on 3x3 complete + partial windows. Returns {cells (KREV_QC, KOUT_FLAG, KREV_SRC on
    the product's field times), times, thr_a, thr_b, thr_a_partial}."""
    from krev_qc import flag_rows, kind_thresholds, rows_3x3_partial, score_3x3
    rows = rows_3x3_partial(product)
    assert np.array_equal(rows["times"], inp.fields[product]["time"])
    score = score_3x3(product, rows)
    with np.errstate(invalid="ignore"):
        maxabs = np.nanmax(np.abs(rows["X"]), axis=1)
    thr = kind_thresholds(maxabs, rows["complete"], score, p.top_frac)
    res = flag_rows(product, rows, score, inp.fields, inp.tindex, 3, thr, p)
    return {"cells": res["cells"], "times": rows["times"], "thr_a": thr["thr_a_full"],
            "thr_b": thr["thr_b_full"], "thr_a_partial": thr["thr_a_partial"]}


def chain_one(product, inp, params, out_path=None):
    """Run KREV_QC on the whole archive of `product` and write its chain file. Returns counts."""
    import datetime
    import json

    from kernel_features import PRODUCTS
    from kernel_qc_flag import BAD, PROB_BAD, Params

    src = PRODUCTS[product][0]
    out_path = out_path or DEFAULT_OUT[product]
    n = len(inp.fields[product]["time"])
    res = krev_partial(product, inp, Params(**params))
    with xr.open_dataset(src) as ds:
        file_times = ds["time"].values
    names = chain_var_names(product)
    cells = align_to_file_times(res["times"], file_times, {k: res["cells"][k] for k in names})
    krev = cells["KREV_QC"]
    flagged = int(np.isin(krev, (PROB_BAD, BAD)).any(axis=(1, 2)).sum())
    if product in EXPECTED_FLAGGED_FIELDS and flagged != EXPECTED_FLAGGED_FIELDS[product]:
        print(f"note: {flagged} flagged fields, the WP4 report has {EXPECTED_FLAGGED_FIELDS[product]}")
    counts = {"timestamps_file": len(file_times), "timestamps_krev": n, "flagged_fields": flagged,
              "krev3_cells": int((krev == PROB_BAD).sum()), "krev4_cells": int((krev == BAD).sum()),
              "kout_cells": int((cells["KOUT_FLAG"] == 1).sum()),
              "first_krev_time": str(res["times"][0])[:19] if n else ""}
    attrs = {
        "test_order": "1 EU HFR Node tests (as delivered) -> 2 KREV_QC on EU-good cells (QCflag 1/2) -> 3 QCflag_combined",
        "policy": "flag only: no value changed or removed",
        "krev_params": json.dumps(params),
        "thr_a": float(res["thr_a"]),
        "thr_b": float(res["thr_b"]),
        "thr_a_partial": float(res["thr_a_partial"]),
        "windows": "3x3 complete + partial",
        "flagged_fields": flagged,
        "software_commit": _git_commit(),
        "run_date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_chain_file(src, out_path, cells, attrs, product=product)
    print(f"{product}: file timestamps {len(file_times)} (KREV {n}); KREV 3 cells {counts['krev3_cells']}, "
          f"KREV 4 cells {counts['krev4_cells']}, KOUT cells {counts['kout_cells']}; fields flagged {flagged}; "
          f"thresholds {res['thr_a']:.5f} / {res['thr_b']:.5f}")
    print(f"written: {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)")
    return counts


def main():
    import argparse
    import json

    from kernel_qc_flag import load_inputs

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--product", default="total", choices=["total", *RADIALS, "radials"])
    ap.add_argument("--out", type=Path, default=None, help="output NetCDF (single product only)")
    a = ap.parse_args()
    products = list(RADIALS) if a.product == "radials" else [a.product]
    if a.out and len(products) > 1:
        raise SystemExit("--out only works with a single product")
    params = json.loads(PARAMS_PATH.read_text())
    inp = load_inputs()
    counts = {p: chain_one(p, inp, params, a.out) for p in products}
    if a.product == "radials":
        total = sum(c["flagged_fields"] for c in counts.values())
        print(f"radials together: {total} flagged fields")


if __name__ == "__main__":
    main()
