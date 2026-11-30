"""WP4 Task 2: year-weighted seasonal climatology from the clean file B.

Every year weighs the same: per cell, each quantity is first computed per
season-year (e.g. JJA 2022); a season-year qualifies if its coverage >= 10 % of its half-hours in the
period; the climatology is the unweighted mean over qualifying years and is kept only with >= 2 of
them. Winter of year Y = Dec (Y-1) + Jan + Feb (Y). Periods: whole archive, P1 (AURI+PIRA), P2 (4
stations). Two variabilities: within-season (mean of yearly stds) and interannual (std of yearly means).
Run: python scripts/climatology.py --product total|radials
"""
import warnings

import numpy as np
import pandas as pd

SEASONS = ("DJF", "MAM", "JJA", "SON")
MIN_COVERAGE_PCT = 10.0
MIN_YEARS = 2
_SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                    6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def season_labels(times):
    """(season, season-year) per time; December belongs to the following year's winter."""
    idx = pd.DatetimeIndex(np.asarray(times, dtype="datetime64[ns]"))
    season = np.array([_SEASON_OF_MONTH[m] for m in idx.month])
    year = idx.year.to_numpy() + (idx.month == 12)
    return season, year


def _nan_stats(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis), np.nanstd(x, axis=axis)


def _season_year_index(times, sel):
    """[((season, year), time indices)] for every season-year with >= 1 selected half-hour, in time order."""
    season, year = season_labels(times)
    sel = np.asarray(sel, bool)
    keys = sorted({(s, int(y)) for s, y in zip(season[sel], year[sel])},
                  key=lambda k: (k[1], SEASONS.index(k[0])))
    return [((s, y), np.nonzero(sel & (season == s) & (year == y))[0]) for s, y in keys]


def season_year_stats(u, v, times, sel):
    """Per season-year inside `sel`: n_valid, coverage %, means and within-season stds (ddof 0).
    Arrays (n_keys, lat, lon); keys = sorted list of (season, year) with >= 1 selected half-hour."""
    index = _season_year_index(times, sel)
    keys = [k for k, _ in index]
    out = {n: [] for n in ("n_valid", "coverage", "u_mean", "v_mean", "speed_mean", "u_std", "v_std", "speed_std")}
    for _, idx in index:
        uu, vv = u[idx], v[idx]
        ok = np.isfinite(uu) & np.isfinite(vv)
        uu, vv = np.where(ok, uu, np.nan), np.where(ok, vv, np.nan)
        sp = np.hypot(uu, vv)
        n = ok.sum(axis=0)
        out["n_valid"].append(n)
        out["coverage"].append(100.0 * n / len(idx))
        for name, arr in (("u", uu), ("v", vv), ("speed", sp)):
            m, sd = _nan_stats(arr)
            out[f"{name}_mean"].append(m)
            out[f"{name}_std"].append(sd)
    res = {k: np.array(vals) for k, vals in out.items()}
    res["keys"] = keys
    return res


def radial_season_year_stats(rdva, times, sel):
    """Radial version: per season-year n_valid, coverage %, mean RDVA (signed),
    mean |RDVA|, within-season std of RDVA (ddof 0). Same season-years as season_year_stats."""
    index = _season_year_index(times, sel)
    out = {n: [] for n in ("n_valid", "coverage", "rdva_mean", "rdva_abs_mean", "rdva_std")}
    for _, idx in index:
        r = rdva[idx]
        n = np.isfinite(r).sum(axis=0)
        out["n_valid"].append(n)
        out["coverage"].append(100.0 * n / len(idx))
        m, sd = _nan_stats(r)
        out["rdva_mean"].append(m)
        out["rdva_std"].append(sd)
        out["rdva_abs_mean"].append(_nan_stats(np.abs(r))[0])
    res = {k: np.array(vals) for k, vals in out.items()}
    res["keys"] = [k for k, _ in index]
    res["shape"] = tuple(np.shape(rdva)[1:])
    return res


def _qualifying(sy, season, min_cov, min_years):
    """Indices of `season`'s season-years, mask of qualifying years, n_years and keep mask."""
    seasons_of_keys = np.array([k[0] for k in sy["keys"]])
    k = np.nonzero(seasons_of_keys == season)[0]
    if not len(k):
        return k, None, None, None
    q = sy["coverage"][k] >= min_cov
    n_years = q.sum(axis=0)
    return k, q, n_years, n_years >= min_years


def _over_years(arr, k, q, keep, ddof=None):
    """Unweighted mean (ddof None) or std (ddof given) over qualifying years; NaN where not kept."""
    a = np.where(q, arr[k], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = np.nanmean(a, axis=0) if ddof is None else np.nanstd(a, axis=0, ddof=ddof)
    return np.where(keep, r, np.nan)


RADIAL_CLIM_NAMES = ("rdva_mean", "rdva_abs_mean", "rdva_std_within", "rdva_std_interannual", "coverage_mean")


def radial_aggregate_years(sy, min_cov=MIN_COVERAGE_PCT, min_years=MIN_YEARS, shape=None):
    """Radial climatology (4 seasons, lat, lon): unweighted mean over qualifying season-years, as for
    Total. An empty selection gives all-NaN / n_years 0 (grid shape from `sy` or `shape`)."""
    shape = tuple(shape or sy.get("shape") or sy["rdva_mean"].shape[1:])
    out = {n: np.full((len(SEASONS),) + shape, np.nan) for n in RADIAL_CLIM_NAMES}
    out["n_years"] = np.zeros((len(SEASONS),) + shape, dtype=np.int16)
    for i, s in enumerate(SEASONS):
        k, q, n_years, keep = _qualifying(sy, s, min_cov, min_years)
        if not len(k):
            continue
        out["n_years"][i] = n_years
        out["rdva_mean"][i] = _over_years(sy["rdva_mean"], k, q, keep)
        out["rdva_abs_mean"][i] = _over_years(sy["rdva_abs_mean"], k, q, keep)
        out["rdva_std_within"][i] = _over_years(sy["rdva_std"], k, q, keep)
        out["rdva_std_interannual"][i] = _over_years(sy["rdva_mean"], k, q, keep, ddof=1)
        out["coverage_mean"][i] = _over_years(sy["coverage"], k, q, keep)
    return out


def aggregate_years(sy, min_cov=MIN_COVERAGE_PCT, min_years=MIN_YEARS):
    """Unweighted mean over qualifying season-years -> arrays (4 seasons, lat, lon)."""
    shape = sy["u_mean"].shape[1:] if len(sy["keys"]) else None
    names = ["u_mean", "v_mean", "speed_of_mean", "speed_mean", "u_std_within", "v_std_within",
             "speed_std_within", "u_std_interannual", "v_std_interannual", "speed_std_interannual", "coverage_mean"]
    out = {n: np.full((len(SEASONS),) + shape, np.nan) for n in names}
    out["n_years"] = np.zeros((len(SEASONS),) + shape, dtype=np.int16)
    for i, s in enumerate(SEASONS):
        k, q, n_years, keep = _qualifying(sy, s, min_cov, min_years)
        if not len(k):
            continue
        out["n_years"][i] = n_years

        def over_years(arr, ddof=None):
            return _over_years(arr, k, q, keep, ddof)

        for name in ("u", "v", "speed"):
            out[f"{name}_mean"][i] = over_years(sy[f"{name}_mean"])
            out[f"{name}_std_within"][i] = over_years(sy[f"{name}_std"])
            out[f"{name}_std_interannual"][i] = over_years(sy[f"{name}_mean"], ddof=1)
        out["coverage_mean"][i] = over_years(sy["coverage"])
        out["speed_of_mean"][i] = np.hypot(out["u_mean"][i], out["v_mean"][i])
    return out


# ---- NetCDF output ---------------------------------------------------------------------------------
PERIOD_NAMES = ("all", "P1", "P2")
_VAR_META = {
    "u_mean": ("m s-1", "Seasonal mean eastward velocity (mean over years of yearly seasonal means)"),
    "v_mean": ("m s-1", "Seasonal mean northward velocity (mean over years of yearly seasonal means)"),
    "speed_of_mean": ("m s-1", "Speed of the seasonal mean vector"),
    "speed_mean": ("m s-1", "Seasonal mean current speed (mean over years of yearly mean speeds)"),
    "u_std_within": ("m s-1", "Within-season std of eastward velocity (mean over years)"),
    "v_std_within": ("m s-1", "Within-season std of northward velocity (mean over years)"),
    "speed_std_within": ("m s-1", "Within-season std of speed (mean over years)"),
    "u_std_interannual": ("m s-1", "Interannual std of the yearly seasonal mean eastward velocity"),
    "v_std_interannual": ("m s-1", "Interannual std of the yearly seasonal mean northward velocity"),
    "speed_std_interannual": ("m s-1", "Interannual std of the yearly seasonal mean speed"),
    "coverage_mean": ("percent", "Mean coverage of the qualifying season-years"),
    "n_years": ("1", "Number of qualifying season-years (coverage >= threshold)"),
}
_BY_YEAR = {"n_valid": "1", "coverage": "percent", "u_mean": "m s-1", "v_mean": "m s-1", "speed_mean": "m s-1",
            "u_std": "m s-1", "v_std": "m s-1", "speed_std": "m s-1"}
_RADIAL_VAR_META = {
    "rdva_mean": ("m s-1", "Seasonal mean radial velocity, positive = away from the station "
                           "(mean over years of yearly seasonal means)"),
    "rdva_abs_mean": ("m s-1", "Seasonal mean absolute radial velocity |RDVA| (mean over years of yearly means)"),
    "rdva_std_within": ("m s-1", "Within-season std of radial velocity (mean over years)"),
    "rdva_std_interannual": ("m s-1", "Interannual std of the yearly seasonal mean radial velocity"),
    "coverage_mean": ("percent", "Mean coverage of the qualifying season-years"),
    "n_years": ("1", "Number of qualifying season-years (coverage >= threshold)"),
}
_RADIAL_BY_YEAR = {"n_valid": "1", "coverage": "percent", "rdva_mean": "m s-1", "rdva_abs_mean": "m s-1",
                   "rdva_std": "m s-1"}
RADIAL_NOTE = ("Radial data: RDVA is only the velocity component along the line to the station (positive = away "
               "from the station). Flow across that line is invisible, so a small mean RDVA does not mean weak "
               "currents.")
CSPD_CAVEAT = ("CSPD_QC (max 1.0 m/s) also removes genuine extreme currents (e.g. strong Bora events); the clean "
               "data used here therefore under-represent the strongest winter currents. See "
               "total_cspd_removed_by_season.csv and WP4_usage_notes.md.")


_TIME_SERIES_ATTRS = ("time_coverage_resolution", "time_coverage_duration", "data_update_frequence")


def write_climatology(out, clim, sy_all, lat, lon, times, src_attrs, run_date, product="total", source_name="",
                      lat_attrs=None, lon_attrs=None):
    """clim: {period: aggregate_years(...)}; sy_all: season_year_stats over the whole archive."""
    import xarray as xr

    from delivery_attrs import fix_global_attrs, safe_write

    coords = {"period": list(PERIOD_NAMES), "season": list(SEASONS), "latitude": lat, "longitude": lon}
    ds = xr.Dataset(coords=coords)
    ds["latitude"].attrs = dict(lat_attrs or {"units": "degrees_north", "standard_name": "latitude", "axis": "Y"})
    ds["longitude"].attrs = dict(lon_attrs or {"units": "degrees_east", "standard_name": "longitude", "axis": "X"})
    radial = product != "total"
    var_meta, by_year = (_RADIAL_VAR_META, _RADIAL_BY_YEAR) if radial else (_VAR_META, _BY_YEAR)
    for name, (units, long_name) in var_meta.items():
        arr = np.stack([clim[p][name] for p in PERIOD_NAMES])
        cell = "time: mean within season-years, then unweighted mean over years" if name != "n_years" else ""
        attrs = {"units": units, "long_name": long_name}
        if cell:
            attrs["cell_methods"] = cell
        ds[name] = xr.DataArray(arr, dims=("period", "season", "latitude", "longitude"), attrs=attrs)
    ds["sy_season"] = xr.DataArray([k[0] for k in sy_all["keys"]], dims="season_year",
                                   attrs={"long_name": "Season of each season-year (whole archive)"})
    ds["sy_year"] = xr.DataArray([k[1] for k in sy_all["keys"]], dims="season_year",
                                 attrs={"long_name": "Year of each season-year (DJF: year of Jan/Feb)"})
    for name, units in by_year.items():
        ds[f"{name}_by_year"] = xr.DataArray(sy_all[name], dims=("season_year", "latitude", "longitude"),
                                             attrs={"units": units, "long_name": f"{name} per season-year (whole archive)"})
    attrs = {k: v for k, v in src_attrs.items()
             if not k.startswith(("qc_clean_", "qc_chain_")) and k not in _TIME_SERIES_ATTRS}
    original_comment = src_attrs.get("comment", "")
    caveat = CSPD_CAVEAT.replace("total_cspd_removed_by_season.csv", f"{product}_cspd_removed_by_season.csv")
    attrs = fix_global_attrs(attrs, times, "climatology", product,
                             "climatology.py: year-weighted seasonal climatology from the clean file", run_date)
    attrs.update({
        "title": f"{src_attrs.get('title', '').split(' (clean')[0]} - seasonal climatology".strip(" -"),
        "clim_source": source_name,
        "clim_min_coverage_pct": MIN_COVERAGE_PCT,
        "clim_min_years": MIN_YEARS,
        "clim_year_weighting": ("each season-year qualifies if coverage >= clim_min_coverage_pct; climatology = "
                                "unweighted mean over qualifying years, NaN if fewer than clim_min_years"),
        "clim_seasons": "DJF (Dec of previous year + Jan + Feb), MAM, JJA, SON",
        "clim_periods": "all = whole archive; P1 2021-01-01..2023-02-28 (AURI+PIRA); P2 2023-06-01..2026-07-31 (4 stations)",
        "comment": f"{caveat} Source comment: {original_comment}" if original_comment else caveat,
    })
    if radial:
        attrs["clim_radial_note"] = RADIAL_NOTE
    ds.attrs = attrs
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
    safe_write(ds, out, enc)


# ---- CSPD table ------------------------------------------------------------------------------------
def cspd_removed_by_season(cspd, data, times, periods):
    """Rows period x season: data vectors, vectors with CSPD_QC >= 3, share (%). cspd/data (time, lat, lon)."""
    from qc_chain_results import period_mask

    season, _ = season_labels(times)
    bad_t = ((np.asarray(cspd) >= 3) & data).reshape(len(times), -1).sum(axis=1)
    data_t = np.asarray(data).reshape(len(times), -1).sum(axis=1)
    rows = []
    for pname, sel in periods.items():
        for s in SEASONS:
            m = sel & (season == s)
            n, b = int(data_t[m].sum()), int(bad_t[m].sum())
            rows.append({"period": pname, "season": s, "data_vectors": n, "cspd_bad": b,
                         "cspd_bad_%_of_data": 100.0 * b / n if n else np.nan})
    return pd.DataFrame(rows)


# ---- figures ---------------------------------------------------------------------------------------
def _season_row(fig, axes, lat, lon, fields, vmin, vmax, cmap, label, titles, arrows=None, scale=None):
    import cartopy.crs as ccrs

    from qc_chain_results import _gulf_axis

    for j, ax in enumerate(axes):
        im = _gulf_axis(ax, lat, lon, fields[j], vmin, vmax, titles[j], left_labels=(j == 0))
        im.set_cmap(cmap)
        if arrows is not None:
            uu, vv = arrows[0][j], arrows[1][j]
            X, Y = np.meshgrid(lon, lat)
            q = ax.quiver(X, Y, uu, vv, transform=ccrs.PlateCarree(), scale=scale, scale_units="inches",
                          width=0.004, color="k", zorder=5)
            if j == len(axes) - 1:
                ax.quiverkey(q, 0.80, -0.16, 0.1, "0.1 m/s", labelpos="E", fontproperties={"size": 7})
    fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02, label=label)


def plot_period(c, period_title, lat, lon, scales, out_dir, product):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    from qc_chain_results import COLOR_INK

    proj = {"projection": ccrs.PlateCarree()}
    # 1 mean vectors on mean speed
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), dpi=150, subplot_kw=proj)
    _season_row(fig, axes, lat, lon, c["speed_mean"], 0, scales["speed"], "YlGnBu", "mean speed (m/s)",
                [f"{s}" for s in SEASONS], arrows=(c["u_mean"], c["v_mean"]), scale=scales["arrow"])
    fig.suptitle(f"{product}: seasonal mean current (arrows) on mean speed, {period_title}", color=COLOR_INK, fontsize=10)
    fig.savefig(out_dir / f"{product}_clim_mean_{period_title.split()[0]}.png", bbox_inches="tight")
    plt.close(fig)
    # 2 variability
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), dpi=150, subplot_kw=proj)
    _season_row(fig, axes[0], lat, lon, c["speed_std_within"], 0, scales["within"], "YlOrBr",
                "within-season std of speed (m/s)", [f"{s} within-season" for s in SEASONS])
    _season_row(fig, axes[1], lat, lon, c["speed_std_interannual"], 0, scales["inter"], "YlOrBr",
                "year-to-year std of mean speed (m/s)", [f"{s} year-to-year" for s in SEASONS])
    fig.suptitle(f"{product}: seasonal variability of current speed, {period_title}", color=COLOR_INK, fontsize=10)
    fig.savefig(out_dir / f"{product}_clim_variability_{period_title.split()[0]}.png", bbox_inches="tight")
    plt.close(fig)
    # 3 number of qualifying years
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), dpi=150, subplot_kw=proj)
    ny = c["n_years"].astype(float)
    ny[ny == 0] = np.nan
    _season_row(fig, axes, lat, lon, ny, 0.5, scales["nyears"] + 0.5,
                plt.get_cmap("viridis", scales["nyears"]), f"qualifying years (values need >= {MIN_YEARS})",
                [f"{s}" for s in SEASONS])
    fig.suptitle(f"{product}: number of season-years with >= {MIN_COVERAGE_PCT:.0f}% coverage, {period_title}",
                 color=COLOR_INK, fontsize=10)
    fig.savefig(out_dir / f"{product}_clim_nyears_{period_title.split()[0]}.png", bbox_inches="tight")
    plt.close(fig)


def rdva_scales(clims, dominance=None):
    """{station: {period: radial_aggregate_years(...)}} -> ({station: scales}, {name: [own-scale stations]}).
    Limits shared by all stations and periods (98th percentile; rdva = symmetric limit from |rdva_mean|);
    a station dominating by > `dominance` x keeps its own limit (same rule as qc_chain_results)."""
    from qc_chain_results import DOMINANCE, _p98, shared_vmax

    dominance = DOMINANCE if dominance is None else dominance
    per = {
        "rdva": lambda c: np.abs(c["rdva_mean"]),
        "abs": lambda c: c["rdva_abs_mean"],
        "within": lambda c: c["rdva_std_within"],
        "inter": lambda c: c["rdva_std_interannual"],
    }
    sc = {st: {} for st in clims}
    alone_all = {}
    for name, fn in per.items():
        v, alone = shared_vmax({st: [fn(c) for c in cs.values()] for st, cs in clims.items()}, _p98, dominance)
        for st in clims:
            sc[st][name] = v[st]
        if alone:
            alone_all[name] = alone
    ny = max(int(c["n_years"].max()) for cs in clims.values() for c in cs.values())
    for st in clims:
        sc[st]["nyears"] = max(ny, 1)
    return sc, alone_all


def _mark_station(axes, product):
    import cartopy.crs as ccrs

    from persistent_bad_cells import STATIONS
    s_lat, s_lon = STATIONS[product]
    for ax in np.ravel(axes):
        ax.plot(s_lon, s_lat, marker="^", markersize=10, markerfacecolor="none", markeredgecolor="#c0392b",
                markeredgewidth=1.6, transform=ccrs.PlateCarree(), zorder=6)


def plot_radial_period(c, period_title, lat, lon, scales, out_dir, product):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    from qc_chain_results import COLOR_INK

    S = product.upper()
    tag = period_title.split()[0]
    proj = {"projection": ccrs.PlateCarree()}
    caution = f"shows only the flow along the line to {S}; flow across it is invisible"
    # 1 mean RDVA (signed) + mean |RDVA|
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), dpi=150, subplot_kw=proj)
    _season_row(fig, axes[0], lat, lon, c["rdva_mean"], -scales["rdva"], scales["rdva"], "RdBu_r",
                "mean RDVA (m/s)\nred = away from station\nblue = towards", [f"{s} mean RDVA" for s in SEASONS])
    _season_row(fig, axes[1], lat, lon, c["rdva_abs_mean"], 0, scales["abs"], "YlGnBu", "mean |RDVA| (m/s)",
                [f"{s} mean |RDVA|" for s in SEASONS])
    _mark_station(axes, product)
    fig.suptitle(f"{S}: seasonal mean radial velocity, {period_title} \u2014 {caution}", color=COLOR_INK, fontsize=10)
    fig.savefig(out_dir / f"{product}_clim_mean_{tag}.png", bbox_inches="tight")
    plt.close(fig)
    # 2 variability
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), dpi=150, subplot_kw=proj)
    _season_row(fig, axes[0], lat, lon, c["rdva_std_within"], 0, scales["within"], "YlOrBr",
                "within-season std of RDVA (m/s)", [f"{s} within-season" for s in SEASONS])
    _season_row(fig, axes[1], lat, lon, c["rdva_std_interannual"], 0, scales["inter"], "YlOrBr",
                "year-to-year std of mean RDVA (m/s)", [f"{s} year-to-year" for s in SEASONS])
    _mark_station(axes, product)
    fig.suptitle(f"{S}: seasonal variability of radial velocity, {period_title}", color=COLOR_INK, fontsize=10)
    fig.savefig(out_dir / f"{product}_clim_variability_{tag}.png", bbox_inches="tight")
    plt.close(fig)
    # 3 number of qualifying years
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), dpi=150, subplot_kw=proj)
    ny = c["n_years"].astype(float)
    ny[ny == 0] = np.nan
    _season_row(fig, axes, lat, lon, ny, 0.5, scales["nyears"] + 0.5,
                plt.get_cmap("viridis", scales["nyears"]), f"qualifying years (values need >= {MIN_YEARS})",
                [f"{s}" for s in SEASONS])
    _mark_station(axes, product)
    fig.suptitle(f"{S}: number of season-years with >= {MIN_COVERAGE_PCT:.0f}% coverage, {period_title}",
                 color=COLOR_INK, fontsize=10)
    fig.savefig(out_dir / f"{product}_clim_nyears_{tag}.png", bbox_inches="tight")
    plt.close(fig)


def _period_selections(times):
    from qc_chain_results import PERIODS, period_mask

    sels = {"all": np.ones(len(times), bool)}
    for label, period in PERIODS.items():
        if label.startswith("P1"):
            sels["P1"] = period_mask(times, period)
        elif label.startswith("P2"):
            sels["P2"] = period_mask(times, period)
    return sels


def main_radials(run_date, fig_dir, rep_dir):
    import xarray as xr

    from qc_chain import DEFAULT_OUT, RADIALS
    from qc_chain_results import STATION_FIG_PERIODS
    from qc_deliver import DEFAULT_CLEAN

    clims, grid = {}, {}
    for p in RADIALS:
        with xr.open_dataset(DEFAULT_CLEAN[p]) as b:
            r = b["RDVA"].squeeze("depth").values
            times, lat, lon = b["time"].values, b["latitude"].values, b["longitude"].values
            src_attrs = dict(b.attrs)
            lat_attrs = {k: v for k, v in b["latitude"].attrs.items() if k not in ("_FillValue", "ancillary_variables")}
            lon_attrs = {k: v for k, v in b["longitude"].attrs.items() if k not in ("_FillValue", "ancillary_variables")}
        with xr.open_dataset(DEFAULT_OUT[p]) as fa:
            cspd = fa["CSPD_QC"].squeeze("depth").values
            data = np.isfinite(fa["QCflag"].squeeze("depth").values)
        sels = _period_selections(times)
        sy, clim = {}, {}
        for name, sel in sels.items():
            sy[name] = radial_season_year_stats(r, times, sel)
            clim[name] = radial_aggregate_years(sy[name])
        out = DEFAULT_CLEAN[p].parent / f"hfr_nadr_{p}_climatology_seasonal.nc"
        write_climatology(out, clim, sy["all"], lat, lon, times, src_attrs, run_date, p, DEFAULT_CLEAN[p].name,
                          lat_attrs=lat_attrs, lon_attrs=lon_attrs)
        print(f"written: {out} ({out.stat().st_size / 1e6:.1f} MB)")
        tab = cspd_removed_by_season(cspd, data, times, sels)
        tab.to_csv(rep_dir / f"{p}_cspd_removed_by_season.csv", index=False, float_format="%.3f")
        del r, cspd, data
        clims[p], grid[p] = clim, (lat, lon)
        for name, c in clim.items():
            print(f"{p} {name}: cells with a value per season",
                  [int(np.isfinite(c["rdva_mean"][i]).sum()) for i in range(4)], "max n_years", int(c["n_years"].max()))

    sc, alone = rdva_scales(clims)
    for name, st in alone.items():
        print(f"WARNING: '{name}' maps: {', '.join(st)} on its own scale (dominates the others)")
    print("colour limits:", {p: {k: round(float(v), 3) for k, v in s_.items()} for p, s_ in sc.items()})
    titles = {"all": "all 2021-01..2026-07", "P1": "P1 2021-01..2023-02 (AURI+PIRA)",
              "P2": "P2 2023-06..2026-07 (4 stations)"}
    for p in RADIALS:
        for name in ("all",) + STATION_FIG_PERIODS[p]:
            plot_radial_period(clims[p][name], titles[name], *grid[p], sc[p], fig_dir, p)
    print("saved figures in", fig_dir)


def main():
    import argparse
    import datetime
    from pathlib import Path

    import xarray as xr

    from kernel_features import PROJECT_ROOT
    from qc_chain import DEFAULT_OUT
    from qc_chain_results import PERIODS, period_mask
    from qc_deliver import DEFAULT_CLEAN

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--product", default="total", choices=["total", "radials"])
    a = ap.parse_args()
    p = a.product
    run_date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / "wp4_climatology"
    rep_dir = PROJECT_ROOT / "outputs" / "reports" / "wp4_climatology"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    if p == "radials":
        return main_radials(run_date, fig_dir, rep_dir)
    out = PROJECT_ROOT / "data" / "processed" / p / f"hfr_nadr_{p}_climatology_seasonal.nc"

    with xr.open_dataset(DEFAULT_CLEAN[p]) as b:
        u = b["EWCT"].squeeze("depth").values
        v = b["NSCT"].squeeze("depth").values
        times, lat, lon = b["time"].values, b["latitude"].values, b["longitude"].values
        src_attrs = dict(b.attrs)
        lat_attrs = {k: v for k, v in b["latitude"].attrs.items() if k not in ("_FillValue", "ancillary_variables")}
        lon_attrs = {k: v for k, v in b["longitude"].attrs.items() if k not in ("_FillValue", "ancillary_variables")}
    with xr.open_dataset(DEFAULT_OUT[p]) as fa:
        cspd = fa["CSPD_QC"].squeeze("depth").values
        data = np.isfinite(fa["QCflag"].squeeze("depth").values)

    sels = {"all": np.ones(len(times), bool)}
    for label, period in PERIODS.items():
        if label.startswith("P1"):
            sels["P1"] = period_mask(times, period)
        elif label.startswith("P2"):
            sels["P2"] = period_mask(times, period)
    sy, clim = {}, {}
    for name, sel in sels.items():
        sy[name] = season_year_stats(u, v, times, sel)
        clim[name] = aggregate_years(sy[name])
    write_climatology(out, clim, sy["all"], lat, lon, times, src_attrs, run_date, p, DEFAULT_CLEAN[p].name,
                      lat_attrs=lat_attrs, lon_attrs=lon_attrs)
    print(f"written: {out} ({out.stat().st_size / 1e6:.1f} MB)")

    tab = cspd_removed_by_season(cspd, data, times, sels)
    tab.to_csv(rep_dir / f"{p}_cspd_removed_by_season.csv", index=False, float_format="%.3f")
    print(tab.to_string(index=False))

    def pct(name, q):
        return float(np.nanpercentile(np.concatenate([clim[k][name].ravel() for k in clim]), q))
    scales = {"speed": pct("speed_mean", 98), "within": pct("speed_std_within", 98),
              "inter": pct("speed_std_interannual", 98), "arrow": 0.5,
              "nyears": int(max(clim[k]["n_years"].max() for k in clim))}
    titles = {"all": "all 2021-01..2026-07", "P1": "P1 2021-01..2023-02 (AURI+PIRA)",
              "P2": "P2 2023-06..2026-07 (4 stations)"}
    for name in clim:
        plot_period(clim[name], titles[name], lat, lon, scales, fig_dir, p)
        c = clim[name]
        print(f"{name}: cells with a value per season", [int(np.isfinite(c["u_mean"][i]).sum()) for i in range(4)],
              "max n_years", int(c["n_years"].max()))
    print("saved figures in", fig_dir)


if __name__ == "__main__":
    main()
