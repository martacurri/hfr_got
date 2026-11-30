"""WP4 delivery: correct the global attributes inherited from the first monthly download.

The unified archive copied its global attributes from the January 2021 file, so time_coverage_*,
id, date_created and history describe one month only. Every delivered file (flagged A, clean B,
climatology) passes its attributes through fix_global_attrs(); the original values are kept as
source_<name>. Data values are never touched (flag-only policy).
"""
import os
from pathlib import Path

import numpy as np

_FIXED = ("time_coverage_start", "time_coverage_end", "date_created", "date_modified", "metadata_date_stamp", "id")


def _iso(t):
    return np.datetime_as_string(np.datetime64(t, "s"), unit="s") + "Z"


def fix_global_attrs(attrs, times, kind, product, step, run_date):
    """New dict: real time coverage, run date, new id, one appended history line; originals of
    changed keys kept once as source_<key> (an existing source_<key> is never overwritten)."""
    out = dict(attrs)
    t = np.asarray(times, dtype="datetime64[ns]")
    start, end = t.min(), t.max()
    new = {
        "time_coverage_start": _iso(start),
        "time_coverage_end": _iso(end),
        "date_created": run_date,
        "date_modified": run_date,
        "metadata_date_stamp": run_date,
        "id": f"{product}_{kind}_{np.datetime_as_string(start, unit='D')}_{np.datetime_as_string(end, unit='D')}",
    }
    for key in _FIXED:
        old = attrs.get(key)
        if old is not None and old != new[key] and f"source_{key}" not in out:
            out[f"source_{key}"] = old
        out[key] = new[key]
    line = f"{run_date} {step}"
    out["history"] = f"{attrs['history']}\n{line}" if attrs.get("history") else line
    return out


def safe_write(ds, out, encoding=None):
    """Write `ds` to <out>.tmp, then rename to `out`; on failure remove the .tmp, and explain a
    locked target (Windows: the file is open in another program)."""
    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        ds.to_netcdf(tmp, encoding=encoding or {})
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:
        os.replace(tmp, out)
    except PermissionError as e:
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"cannot replace {out}: it is probably open in another program "
                              f"(ncview, Python, ...). Close it and run again.") from e


def keep_encoding(da):
    """The storage settings of an opened variable that are safe to pass back to to_netcdf."""
    keys = ("dtype", "zlib", "complevel", "shuffle", "chunksizes", "_FillValue", "units", "calendar")
    return {k: v for k, v in da.encoding.items() if k in keys}
