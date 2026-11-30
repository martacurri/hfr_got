"""WP4 Task 1: the three result sets of the integrated QC chain (1 EU Node, 2 KREV_QC, 3 combined).

Reads only the chain output (scripts/qc_chain.py). Definitions (arrays (time, lat, lon)):
  data      = QCflag finite
  EU-bad    = QCflag >= 3            EU-good = QCflag in {1, 2}
  KREV-bad  = EU-good and KREV_QC in {3, 4}   (= "KREV-added": what KREV adds on top of the EU tests)
  not tested= EU-good and KREV_QC == 0 (rim / coast blind zone)
  combined  = QCflag_combined >= 3
Headline percentages are over data cells (EU-bad + KREV-added = combined); the KREV view is also
given over EU-good cells. Results for the whole archive AND for the WP3 station periods P1 (AURI+PIRA)
and P2 (all four stations); Mar-May 2023 is a transition shown in the table only.

Run: python scripts/qc_chain_results.py --product total|radials
"""
import numpy as np
import pandas as pd

from qc_chain import EU_GOOD, KREV_BAD


def _masks(qcflag, krev, combined, kout=None, krev_run=None):
    """krev_run: bool per time step, True where KREV was run (default all). KREV percentages and the
    'not tested' share use only those time steps (IZOL test period: KREV not run)."""
    qc = np.asarray(qcflag, dtype=np.float32)
    k = np.asarray(krev)
    data = np.isfinite(qc)
    eu_good = np.isin(qc, EU_GOOD)
    run = np.ones(qc.shape[0], bool) if krev_run is None else np.asarray(krev_run, bool)
    run = run.reshape((-1,) + (1,) * (qc.ndim - 1))
    eu_good_run = eu_good & run
    m = {
        "data": data,
        "data_run": data & run,
        "eu_good": eu_good,
        "eu_good_run": eu_good_run,
        "eu_bad": data & (qc >= 3),
        "krev_bad": eu_good & np.isin(k, KREV_BAD),          # all KREV flags (EU + KREV = combined)
        "krev_bad_run": eu_good_run & np.isin(k, KREV_BAD),  # numerator of the KREV percentages
        "krev3": eu_good_run & (k == 3),
        "krev4": eu_good_run & (k == 4),
        "not_tested": eu_good_run & (k == 0),
        "comb_bad": np.isfinite(combined) & (np.asarray(combined) >= 3),
    }
    if kout is not None:
        m["kout"] = eu_good & (np.asarray(kout) == 1)
    return m


def _pct(num, den):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 100.0 * num / np.where(den > 0, den, 1), np.nan)


def _squeeze(a):
    a = np.asarray(a)
    return a[:, 0] if a.ndim == 4 else a


def _row(m, sel):
    """Summary-table row for the time indices `sel`."""
    s = {key: int(v[sel].sum()) for key, v in m.items()}
    return {
        "data_cells": s["data"],
        "eu_bad_%_of_data": float(_pct(s["eu_bad"], s["data"])),
        "krev_added_%_of_data": float(_pct(s["krev_bad"], s["data"])),
        "combined_bad_%_of_data": float(_pct(s["comb_bad"], s["data"])),
        "krev_not_tested_%_of_data": float(_pct(s["not_tested"], s["data_run"])),
        "krev_bad_%_of_eugood": float(_pct(s["krev_bad_run"], s["eu_good_run"])),
        "krev_not_tested_%_of_eugood": float(_pct(s["not_tested"], s["eu_good_run"])),
        "krev3_%_of_eugood": float(_pct(s["krev3"], s["eu_good_run"])),
        "krev4_%_of_eugood": float(_pct(s["krev4"], s["eu_good_run"])),
        **({"kout_cells": s["kout"]} if "kout" in s else {}),
    }


# WP3 persistent-bad-cells periods (end day inclusive)
PERIODS = {
    "P1 2021-01..2023-02 (AURI+PIRA)": ("2021-01-01", "2023-02-28"),
    "transition 2023-03..05": ("2023-03-01", "2023-05-31"),
    "P2 2023-06..2026-07 (4 stations)": ("2023-06-01", "2026-07-31"),
}


def period_mask(times, period):
    """Bool over `times`: start day <= t < day after the end day."""
    t = np.asarray(times, dtype="datetime64[ns]")
    start = np.datetime64(period[0], "ns")
    end = np.datetime64(period[1], "D") + np.timedelta64(1, "D")
    return (t >= start) & (t < end.astype("datetime64[ns]"))


def summary_table(qcflag, krev, combined, times, periods=None, kout=None, krev_run=None):
    """Rows 'all', then one per period (if given), then one per year; percentages with the
    denominator in the column name. With `kout` (radials) also the count of EU-good cells with
    KOUT_FLAG 1 (outbursts + confirmed-real reversals)."""
    m = _masks(qcflag, krev, combined, kout, krev_run)
    years = pd.DatetimeIndex(times).year
    rows = {"all": _row(m, slice(None))}
    for label, period in (periods or {}).items():
        rows[label] = _row(m, period_mask(times, period))
    for y in sorted(set(years)):
        rows[str(y)] = _row(m, years == y)
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "period"
    return df


def monthly_series(qcflag, krev, combined, times, krev_run=None):
    """Per calendar month (month start index, missing months included with 0 data cells)."""
    m = _masks(qcflag, krev, combined, krev_run=krev_run)
    per_t = pd.DataFrame({k: v.reshape(len(v), -1).sum(axis=1) for k, v in m.items()},
                         index=pd.DatetimeIndex(times))
    g = per_t.groupby(per_t.index.to_period("M")).sum()
    full = pd.period_range(g.index.min(), g.index.max(), freq="M")
    g = g.reindex(full, fill_value=0)
    g.index = full.to_timestamp()
    out = pd.DataFrame({
        "data_cells": g["data"].astype(int),
        "eu_bad_%_of_data": _pct(g["eu_bad"], g["data"]),
        "krev_bad_%_of_eugood": _pct(g["krev_bad_run"], g["eu_good_run"]),
        "combined_bad_%_of_data": _pct(g["comb_bad"], g["data"]),
    }, index=g.index)
    out.index.name = "month"
    return out


def cell_maps(qcflag, krev, combined, eu_tests, krev_run=None):
    """Per-cell percentages over the whole time axis, (lat, lon); NaN where the denominator is 0.
    KREV maps use only the time steps where KREV was run."""
    m = {k: _squeeze(v).sum(axis=0) for k, v in _masks(qcflag, krev, combined, krev_run=krev_run).items()}
    data = _squeeze(np.isfinite(np.asarray(qcflag, dtype=np.float32)))
    return {
        "eu_bad_pct_of_data": _pct(m["eu_bad"], m["data"]),
        "krev_bad_pct_of_eugood": _pct(m["krev_bad_run"], m["eu_good_run"]),
        "krev_not_tested_pct_of_eugood": _pct(m["not_tested"], m["eu_good_run"]),
        "combined_bad_pct_of_data": _pct(m["comb_bad"], m["data"]),
        "eu_test_bad_pct_of_data": {
            name: _pct((data & (_squeeze(np.asarray(f, dtype=np.float32)) >= 3)).sum(axis=0), m["data"])
            for name, f in eu_tests.items()},
    }


# ---- figures ------------------------------------------------------------------------------------
COLOR_INK = "#0b0b0b"
CMAP = "GnBu"   # same map colour as WP2


def _gulf_axis(ax, lat, lon, field, vmin, vmax, title, left_labels=True, cmap=CMAP):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from persistent_bad_cells import STATIONS
    from plot_qc_flagged_field import _cell_edges

    le, ae = _cell_edges(lon), _cell_edges(lat)
    ax.set_extent([le[0] - 0.01, le[-1] + 0.01, ae[0] - 0.01, ae[-1] + 0.01], crs=ccrs.PlateCarree())
    im = ax.pcolormesh(le, ae, np.ma.masked_invalid(field), cmap=cmap, vmin=vmin, vmax=vmax,
                       transform=ccrs.PlateCarree(), zorder=1)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#e6e3da",
                   edgecolor="#5a5a5a", linewidth=0.6, zorder=2)
    for s, (s_lat, s_lon) in STATIONS.items():
        ax.plot(s_lon, s_lat, marker="^", markersize=6, color="k", transform=ccrs.PlateCarree(), zorder=4)
        ax.text(s_lon + 0.008, s_lat + 0.006, s.upper(), fontsize=6, transform=ccrs.PlateCarree(), zorder=4)
    gl = ax.gridlines(draw_labels=True, linewidth=0, alpha=0)
    gl.top_labels = gl.right_labels = False
    gl.left_labels = left_labels
    gl.xlabel_style = gl.ylabel_style = {"size": 6}
    ax.set_title(title, fontsize=9, color=COLOR_INK, loc="left")
    return im


def _map_figure(panels, lat, lon, vmin, vmax, suptitle, cbar_label, out_path):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), dpi=150, squeeze=False,
                             subplot_kw={"projection": ccrs.PlateCarree()})
    for i, (title, field) in enumerate(panels.items()):
        im = _gulf_axis(axes[0][i], lat, lon, field, vmin, vmax, title, left_labels=(i == 0))
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03, pad=0.03, label=cbar_label)
    fig.suptitle(suptitle, color=COLOR_INK, fontsize=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def _period_grid_figure(rows, columns, lat, lon, suptitle, out_path):
    """rows: {period label: {column title: field}}; columns: {column title: (vmin, vmax, cbar label)}.
    Each column has one scale shared by all rows, so periods are directly comparable."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    nr, nc = len(rows), len(columns)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.3 * nr), dpi=150, squeeze=False,
                             subplot_kw={"projection": ccrs.PlateCarree()})
    for j, (col, (vmin, vmax, label)) in enumerate(columns.items()):
        for i, (period, fields) in enumerate(rows.items()):
            im = _gulf_axis(axes[i][j], lat, lon, fields[col], vmin, vmax, f"{period}\n{col}",
                            left_labels=(j == 0))
        fig.colorbar(im, ax=[axes[i][j] for i in range(nr)], fraction=0.04, pad=0.03, label=label,
                     orientation="horizontal")
    fig.suptitle(suptitle, color=COLOR_INK, fontsize=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_monthly(m, product, out_path, periods=None, test_period=None):
    """Top: EU and combined (% of data cells). Bottom: KREV_QC 3/4 (% of EU-good cells) on its own
    scale, because it is ~1% and would sit flat on the top panel's 0-50% axis."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.6), dpi=150, sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(m.index, m["eu_bad_%_of_data"], label="1 EU Node: bad % of data cells", color="#1f6f8b", linewidth=1.2)
    ax1.plot(m.index, m["combined_bad_%_of_data"], label="3 Combined: bad % of data cells", color="#2b2b2b",
             linewidth=1.0, linestyle="--")
    ax2.plot(m.index, m["krev_bad_%_of_eugood"], label="2 KREV_QC: 3/4 % of EU-good cells", color="#d1495b",
             linewidth=1.2)
    for label, (start, end) in (periods or {}).items():
        if not label.startswith("P"):
            continue
        x0, x1 = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
        for ax in (ax1, ax2):
            ax.axvspan(x0, x1, color="#1f6f8b" if label.startswith("P1") else "#d1495b", alpha=0.07, zorder=0)
        ax1.text(x0 + (x1 - x0) / 2, 0.03, label, transform=ax1.get_xaxis_transform(), ha="center", va="bottom",
                 fontsize=7, color="#555555")
    if test_period:
        x0, x1 = pd.Timestamp(test_period[0]), pd.Timestamp(test_period[1]) + pd.Timedelta(days=1)
        for ax in (ax1, ax2):
            ax.axvspan(x0, x1, facecolor="none", edgecolor="#777777", hatch="///", linewidth=0, zorder=0)
        ax1.text(x0 + (x1 - x0) / 2, 0.93, "IZOL test period\n(KREV not run)", transform=ax1.get_xaxis_transform(),
                 ha="center", va="top", fontsize=6, color="#555555")
    for ax in (ax1, ax2):
        ax.set_ylabel("% of cells", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax1.set_title(f"{product}: monthly flagged share (months without data left blank)", fontsize=9,
                  color=COLOR_INK, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def _markdown(df):
    """Plain markdown table (no tabulate dependency): counts as integers, percentages 2 decimals."""
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, r in df.iterrows():
        cells = [str(idx)] + [f"{int(v):,}" if c == "data_cells" else f"{v:.2f}" for c, v in r.items()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


EU_TESTS = {"total": ["VART_QC", "CSPD_QC", "DDNS_QC", "GDOP_QC", "POSITION_QC"]}
EU_TESTS.update({s: ["OWTR_QC", "CSPD_QC", "VART_QC", "MDFL_QC", "AVRB_QC", "RDCT_QC", "POSITION_QC"]
                 for s in ("auri", "pira", "tri1", "izol")})
# station periods drawn as maps (P1 = AURI+PIRA only; TRI1/IZOL were not operating)
STATION_FIG_PERIODS = {"total": ("P1", "P2"), "auri": ("P1", "P2"), "pira": ("P1", "P2"),
                       "tri1": ("P2",), "izol": ("P2",)}
OVERVIEW_COLUMNS = ["data_cells", "eu_bad_%_of_data", "krev_added_%_of_data", "combined_bad_%_of_data",
                    "krev_not_tested_%_of_data", "krev3_%_of_eugood", "krev4_%_of_eugood"]


def overview_table(summaries):
    """One row per station from each summary's 'all' row."""
    df = pd.DataFrame({st: s.loc["all", OVERVIEW_COLUMNS] for st, s in summaries.items()}).T
    df.index.name = "station"
    df["data_cells"] = df["data_cells"].astype(int)
    return df


IZOL_TEST_PERIOD = ("2022-10-22", "2023-02-28")   # kept like any other data; KREV_QC 0
DOMINANCE = 3.0   # a station whose 98th percentile is > 3x the next one's gets its own scale


def compute_station(product, path):
    """Everything the figures and tables need for one product; big arrays are dropped afterwards."""
    import xarray as xr

    with xr.open_dataset(path) as ds:
        def sq(v):
            return ds[v].squeeze("depth").values
        qc, krev, comb = sq("QCflag"), sq("KREV_QC"), sq("QCflag_combined")
        kout = sq("KOUT_FLAG") if product != "total" else None
        times, lat, lon = ds["time"].values, ds["latitude"].values, ds["longitude"].values
        data = np.isfinite(qc)
        n_data = data.sum(axis=0)
        eu_maps = {}
        for t in EU_TESTS[product]:
            f = sq(t)
            eu_maps[t] = _pct((data & (f >= 3)).sum(axis=0), n_data)
            del f
    from kernel_features import PRODUCT_START
    start = PRODUCT_START.get(product)
    run = np.ones(len(times), bool) if start is None else (np.asarray(times) >= start)
    summ = summary_table(qc, krev, comb, times, PERIODS, kout=kout, krev_run=run)
    mon = monthly_series(qc, krev, comb, times, krev_run=run)
    maps = cell_maps(qc, krev, comb, {}, krev_run=run)
    maps["eu_test_bad_pct_of_data"] = eu_maps
    pm = {}
    for label, period in PERIODS.items():
        if label.split()[0] in STATION_FIG_PERIODS[product]:
            sel = period_mask(times, period)
            pm[label] = cell_maps(qc[sel], krev[sel], comb[sel], {}, krev_run=run[sel])
    return {"summary": summ, "monthly": mon, "maps": maps, "period_maps": pm, "lat": lat, "lon": lon}


def _p98(arrs):
    a = np.concatenate([np.ravel(x) for x in arrs]) if len(arrs) else np.array([np.nan])
    return float(np.nanpercentile(a, 98)) if np.isfinite(a).any() else np.nan


def _nanmax(arrs):
    a = np.concatenate([np.ravel(x) for x in arrs]) if len(arrs) else np.array([np.nan])
    return float(np.nanmax(a)) if np.isfinite(a).any() else np.nan


def shared_vmax(per_station, how=_p98, dominance=DOMINANCE):
    """{station: [fields]} -> ({station: vmax}, [stations on their own scale]). One shared vmax
    (how() over all stations); a station whose own 98th percentile exceeds `dominance` x the next
    highest station's keeps its own vmax and the others share the rest. Empty/zero -> 1.0."""
    own = {s: _p98(f) for s, f in per_station.items()}
    ranked = sorted((v, s) for s, v in own.items() if np.isfinite(v))
    alone = []
    if len(ranked) >= 2 and ranked[-2][0] > 0 and ranked[-1][0] > dominance * ranked[-2][0]:
        alone = [ranked[-1][1]]
    common = how([f for s, fs in per_station.items() if s not in alone for f in fs])
    out = {}
    for s, fs in per_station.items():
        v = how(fs) if s in alone else common
        out[s] = v if np.isfinite(v) and v > 0 else 1.0
    return out, alone


TRIO = ("1 EU Node (% of data)", "2 KREV_QC 3/4 (% of EU-good)", "3 Combined (% of data)")


def station_scales(results):
    """Colour limits per product, shared across all products in `results` (Total alone = its own)."""
    def fields(fn):
        return {s: fn(r) for s, r in results.items()}
    specs = {
        "trio": (fields(lambda r: [r["maps"]["eu_bad_pct_of_data"], r["maps"]["krev_bad_pct_of_eugood"],
                                   r["maps"]["combined_bad_pct_of_data"]]), _p98),
        "krev": (fields(lambda r: [r["maps"]["krev_bad_pct_of_eugood"]]), _nanmax),
        "tests": (fields(lambda r: [f for f in r["maps"]["eu_test_bad_pct_of_data"].values()
                                    if np.nanmax(f) > 0]), _p98),
        "period_ec": (fields(lambda r: [m[k] for m in r["period_maps"].values()
                                        for k in ("eu_bad_pct_of_data", "combined_bad_pct_of_data")]), _p98),
        "period_k": (fields(lambda r: [m["krev_bad_pct_of_eugood"] for m in r["period_maps"].values()]), _nanmax),
    }
    sc = {s: {} for s in results}
    own_scale = {}
    for name, (per_station, how) in specs.items():
        v, alone = shared_vmax(per_station, how)
        for s in results:
            sc[s][name] = v[s]
        if alone:
            own_scale[name] = alone
    return sc, own_scale


def plot_station(p, r, sc, fig_dir):
    """All result-set figures of one product with the colour limits in `sc`."""
    maps, lat, lon = r["maps"], r["lat"], r["lon"]
    trio = dict(zip(TRIO, (maps["eu_bad_pct_of_data"], maps["krev_bad_pct_of_eugood"],
                           maps["combined_bad_pct_of_data"])))
    _map_figure(trio, lat, lon, 0, sc["trio"], f"{p}: share of flagged vectors per cell, whole archive "
                f"(shared scale)", "% flagged", fig_dir / f"{p}_maps_eu_krev_combined.png")
    _map_figure({"2 KREV_QC 3/4 (% of EU-good), own scale": maps["krev_bad_pct_of_eugood"]}, lat, lon, 0,
                sc["krev"], f"{p}: where KREV_QC adds flags (own scale; ~1% would be blank on the shared scale)",
                "% flagged", fig_dir / f"{p}_krev_own_scale.png")
    _map_figure({"KREV_QC not tested (% of EU-good half-hours)": maps["krev_not_tested_pct_of_eugood"]},
                lat, lon, 0, 100, f"{p}: KREV blind zone (rim / coast, no complete 3x3 window)",
                "% not tested", fig_dir / f"{p}_krev_not_tested.png")
    tests = maps["eu_test_bad_pct_of_data"]
    used = {t: f for t, f in tests.items() if np.nanmax(f) > 0}
    none = [t for t in tests if t not in used]
    if used:
        _map_figure(used, lat, lon, 0, sc["tests"],
                    f"{p}: EU per-test flags, % bad of data cells (no bad values: {', '.join(none) or '-'})",
                    "% bad", fig_dir / f"{p}_eu_tests.png")
    plot_monthly(r["monthly"], p, fig_dir / f"{p}_monthly.png", PERIODS,
                 test_period=IZOL_TEST_PERIOD if p == "izol" else None)
    pm = r["period_maps"]
    eu_col, krev_col, comb_col = TRIO
    rows = {lab: {eu_col: m_["eu_bad_pct_of_data"], krev_col: m_["krev_bad_pct_of_eugood"],
                  comb_col: m_["combined_bad_pct_of_data"]} for lab, m_ in pm.items()}
    _period_grid_figure(rows, {eu_col: (0, sc["period_ec"], "% flagged (EU = combined scale)"),
                               krev_col: (0, sc["period_k"], "% flagged (KREV scale)"),
                               comb_col: (0, sc["period_ec"], "% flagged (EU = combined scale)")},
                        lat, lon, f"{p}: flagged share per cell by station period", fig_dir / f"{p}_maps_by_period.png")
    nt_col = "KREV_QC not tested (% of EU-good)"
    _period_grid_figure({lab: {nt_col: m_["krev_not_tested_pct_of_eugood"]} for lab, m_ in pm.items()},
                        {nt_col: (0, 100, "% not tested")}, lat, lon,
                        f"{p}: KREV blind zone by station period", fig_dir / f"{p}_krev_not_tested_by_period.png")


def main():
    import argparse
    from pathlib import Path

    from kernel_features import PROJECT_ROOT
    from qc_chain import DEFAULT_OUT, RADIALS

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--product", default="total", choices=["total", "radials"])
    ap.add_argument("--in", dest="inp", type=Path, default=None, help="chain output NetCDF (total only)")
    a = ap.parse_args()
    products = list(RADIALS) if a.product == "radials" else ["total"]
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / "wp4_chain"
    rep_dir = PROJECT_ROOT / "outputs" / "reports" / "wp4_chain"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for p in products:
        path = a.inp if (a.inp and p == "total") else DEFAULT_OUT[p]
        r = compute_station(p, path)
        results[p] = r
        summ = r["summary"]
        summ.to_csv(rep_dir / f"{p}_summary.csv", float_format="%.3f")
        (rep_dir / f"{p}_summary.md").write_text(_markdown(summ), encoding="utf-8")
        r["monthly"].to_csv(rep_dir / f"{p}_monthly.csv", float_format="%.3f")
        allrow = summ.loc["all"]
        print(summ.to_string(float_format=lambda x: f"{x:.3f}"))
        print(f"check {p}: EU {allrow['eu_bad_%_of_data']:.4f} + KREV added {allrow['krev_added_%_of_data']:.4f} = "
              f"{allrow['eu_bad_%_of_data'] + allrow['krev_added_%_of_data']:.4f} vs combined "
              f"{allrow['combined_bad_%_of_data']:.4f}")

    sc, own_scale = station_scales(results)
    for name, stations in own_scale.items():
        print(f"WARNING: figure type '{name}': {', '.join(stations)} on its own scale (dominates the others)")
    for p, r in results.items():
        plot_station(p, r, sc[p], fig_dir)
    if a.product == "radials":
        ov = overview_table({p: r["summary"] for p, r in results.items()})
        ov.to_csv(rep_dir / "radials_overview.csv", float_format="%.3f")
        (rep_dir / "radials_overview.md").write_text(_markdown(ov), encoding="utf-8")
        print(ov.to_string(float_format=lambda x: f"{x:.3f}"))
        print("colour limits:", {p: {k: round(v, 3) for k, v in s.items()} for p, s in sc.items()})


if __name__ == "__main__":
    main()
