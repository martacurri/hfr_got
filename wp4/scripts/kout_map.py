"""WP4: where do outbursts occur? Green map of KOUT_FLAG, per cell, whole archive.

Value per cell = % of EU-good cells (QCflag 1/2) with KOUT_FLAG 1, over the hours where KREV was run
(IZOL: from 2023-03-01). Total: outbursts only. Radials: outbursts + confirmed-real reversals (both are
KOUT_FLAG 1). KOUT_FLAG is experimental and information only; the values are not removed.
Cells with fewer than MIN_GOOD EU-good values are shown grey (too little data: e.g.
north-coast Total cells with ~100-400 values would otherwise look like hot spots).

Outputs: outputs/figures/wp4_chain/total_kout_map.png, radials_kout_maps.png (shared scale)
Run: python scripts/kout_map.py
"""
from pathlib import Path

import numpy as np
import xarray as xr

from kernel_features import PRODUCT_START
from qc_chain import DEFAULT_OUT as FILES, EU_GOOD
from qc_chain_results import COLOR_INK, _gulf_axis, _pct

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/figures/wp4_chain"
CMAP = "Greens"
STATIONS = ("auri", "pira", "tri1", "izol")
MIN_GOOD = 1000
LOW_DATA_GREY = "#bdbdbd"


def kout_share(qcflag, kout, krev_run, min_good=MIN_GOOD):
    """(% of EU-good cells (during KREV-run hours) with KOUT_FLAG 1, low-data mask) per (lat, lon).
    The % is NaN where a cell has fewer than min_good EU-good values; the mask marks those with >= 1."""
    run = np.asarray(krev_run, bool)[:, None, None]
    good = np.isin(qcflag, EU_GOOD) & run
    n = good.sum(axis=0)
    share = _pct((good & (kout == 1)).sum(axis=0), n)
    low = (n > 0) & (n < min_good)
    return np.where(low, np.nan, share), low


def load(product):
    with xr.open_dataset(FILES[product]) as ds:
        qc = ds["QCflag"].squeeze("depth").values
        kout = ds["KOUT_FLAG"].squeeze("depth").values
        times, lat, lon = ds["time"].values, ds["latitude"].values, ds["longitude"].values
    start = PRODUCT_START.get(product)
    run = np.ones(len(times), bool) if start is None else times >= start
    share, low = kout_share(qc, kout, run)
    print(f"{product}: KOUT cells {int(((kout == 1) & np.isin(qc, EU_GOOD) & run[:, None, None]).sum()):,}, "
          f"max cell {np.nanmax(share):.2f}%, median {np.nanmedian(share):.2f}%, low-data cells {int(low.sum())}")
    return (share, low), lat, lon


def figure(panels, lat, lon, vmax, suptitle, out_path):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 0.8, 3.6), dpi=150, squeeze=False,
                             subplot_kw={"projection": ccrs.PlateCarree()})
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from plot_qc_flagged_field import _cell_edges

    le, ae = _cell_edges(lon), _cell_edges(lat)
    for i, (title, (field, low)) in enumerate(panels.items()):
        ax = axes[0][i]
        im = _gulf_axis(ax, lat, lon, field, 0, vmax, title, left_labels=(i == 0), cmap=CMAP)
        ax.pcolormesh(le, ae, np.ma.masked_where(~low, low.astype(float)), cmap=ListedColormap([LOW_DATA_GREY]),
                      transform=ccrs.PlateCarree(), zorder=1.5)
    axes[0][0].legend(handles=[Patch(color=LOW_DATA_GREY, label=f"< {MIN_GOOD:,} EU-good values")],
                      loc="upper left", fontsize=6, frameon=True)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03 if n > 1 else 0.05, pad=0.03,
                 label="KOUT_FLAG 1, % of EU-good cells", extend="max")
    fig.suptitle(suptitle, color=COLOR_INK, fontsize=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tot, lat, lon = load("total")
    figure({"Total": tot}, lat, lon, float(np.nanpercentile(tot[0], 98)),
           "Outbursts (KOUT_FLAG, information only), 2021-01 .. 2026-07", OUT / "total_kout_map.png")
    rad = {s.upper(): load(s)[0] for s in STATIONS}
    vmax = float(np.nanpercentile(np.concatenate([v[0].ravel() for v in rad.values()]), 98))
    figure(rad, lat, lon, vmax,
           "Outbursts + confirmed-real reversals (KOUT_FLAG, information only), radials, shared scale",
           OUT / "radials_kout_maps.png")


if __name__ == "__main__":
    main()
