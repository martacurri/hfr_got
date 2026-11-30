"""WP4 Task 2: clean, ready-to-use file B from the flagged file A.

A vector is bad if QCflag_combined >= 3 (3 "probably bad" counts as bad). Bad vectors
get NaN in EWCT, NSCT, UACC, VACC, GDOP (Total) or RDVA, DRVA, EWCT, NSCT, HCSS, EACC (radials); QCflag_combined stays (so a NaN with flag 4 shows why it
is missing). The individual flags (QCflag, *_QC, KREV_QC, KOUT_FLAG, KREV_SRC) stay only in A.
See WP4_usage_notes.md.
Run: python scripts/qc_deliver.py --product total|auri|pira|tri1|izol|radials
"""
from pathlib import Path

import numpy as np
import xarray as xr

from delivery_attrs import fix_global_attrs, keep_encoding, safe_write

MASKED_VARS = ("EWCT", "NSCT", "UACC", "VACC", "GDOP")
RADIAL_MASKED_VARS = ("RDVA", "DRVA", "EWCT", "NSCT", "HCSS", "EACC")
RADIALS = ("auri", "pira", "tri1", "izol")
MASKED_VARS_BY_PRODUCT = {"total": MASKED_VARS, **{s: RADIAL_MASKED_VARS for s in RADIALS}}
_PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
DEFAULT_CLEAN = {"total": _PROCESSED / "total" / "hfr_nadr_total_2021_present_clean.nc",
                 **{s: _PROCESSED / "radials" / s.upper() / f"hfr_nadr_{s}_2021_present_clean.nc" for s in RADIALS}}


def rule_text(product="total"):
    return "vectors with QCflag_combined >= 3 set to NaN in " + ", ".join(MASKED_VARS_BY_PRODUCT[product])


RULE = rule_text("total")


def make_clean(src_a, out_b, run_date, product="total", commit="unknown"):
    src_a, out_b = Path(src_a), Path(out_b)
    if src_a.resolve() == out_b.resolve():
        raise ValueError(f"refusing to overwrite the flagged file {src_a}")
    with xr.open_dataset(src_a) as a:
        comb = a["QCflag_combined"]
        bad = (comb >= 3).values
        b = xr.Dataset(coords=a.coords, attrs=dict(a.attrs))
        encoding = {}
        masked = MASKED_VARS_BY_PRODUCT[product]
        rule = rule_text(product)
        for v in masked:
            vals = a[v].values.copy()
            vals[bad] = np.nan
            vattrs = dict(a[v].attrs)
            if "ancillary_variables" in vattrs:   # the per-test flags are only in file A
                vattrs["ancillary_variables"] = "QCflag_combined"
            b[v] = xr.DataArray(vals, dims=a[v].dims, attrs=vattrs)
            encoding[v] = keep_encoding(a[v])
        b["QCflag_combined"] = a["QCflag_combined"].load()
        for c in b.coords:   # coordinate flags (POSITION_QC) are only in file A
            b[c].attrs.pop("ancillary_variables", None)
        encoding["QCflag_combined"] = keep_encoding(a["QCflag_combined"])
        for c in b.coords:
            encoding[c] = keep_encoding(a[c])
        blanked = int(bad.sum())
        kept = int(np.isfinite(b[masked[0]].values).sum())
        attrs = fix_global_attrs(b.attrs, a["time"].values, "clean", product, f"qc_deliver.py: {rule}", run_date)
        attrs["title"] = f"{attrs.get('title', '')} (clean: QCflag_combined >= 3 removed)".strip()
        attrs.update({"qc_clean_rule": rule, "qc_clean_source": src_a.name, "qc_clean_blanked": blanked,
                      "qc_clean_software_commit": commit})
        b.attrs = attrs
        safe_write(b, out_b, encoding)
    return {"blanked": blanked, "kept": kept}


def main():
    import argparse
    import datetime

    from qc_chain import DEFAULT_OUT, _git_commit

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--product", default="total", choices=["total", *RADIALS, "radials"])
    ap.add_argument("--out", type=Path, default=None, help="output NetCDF (single product only)")
    a = ap.parse_args()
    products = list(RADIALS) if a.product == "radials" else [a.product]
    if a.out and len(products) > 1:
        raise SystemExit("--out only works with a single product")
    run_date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for p in products:
        out = a.out or DEFAULT_CLEAN[p]
        r = make_clean(DEFAULT_OUT[p], out, run_date, p, _git_commit())
        print(f"{p}: blanked {r['blanked']}, kept {r['kept']}; written: {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
