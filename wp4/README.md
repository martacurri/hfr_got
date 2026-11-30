# WP4 — Application of all QC algorithms and the corrected dataset

[`wp4.pdf`](wp4.pdf) — report: the integrated QC chain (existing EU HFR Node tests +
the new kernel test from [WP3](../wp3/)), its application to the whole 2021–2026
archive (Total and the four radial stations), the flagged and clean datasets, the
seasonal climatologies, and the evaluation of the kernel test.

[`WP4_usage_notes.md`](WP4_usage_notes.md) — usage notes for the users of the data:
the three files per product, the meaning of all flags, the climatology method, known
limitations, and short examples of how to read the files (Python, MATLAB).

The finished files (A, B and climatology for Total and each radial station) can be
downloaded directly from the [data page](https://martacurri.github.io/hfr_got/data.html);
the scripts below are only needed to reproduce them. They are run on the same unified
data as WP1–WP3.

## The QC chain in short

Flag only: no value is changed or removed in the flagged file.

1. **EU HFR Node tests**, taken as delivered in the archive (per-test `*_QC` flags and
   the overall `QCflag`, unchanged).
2. **`KREV_QC`** (WP3 kernel reversal test, final WP3 parameters) on the EU-good cells
   only (`QCflag` 1 or 2), on complete **and partial** 3×3 windows: in a partial window
   each half of a kernel is averaged over its EU-good cells only. Complete windows are
   picked by the largest kernel value or the Isolation Forest score (top 0.5%), partial
   windows by the largest kernel value only (their own top 0.5%). Codes: 0 not tested,
   1 good, 3 probably bad, 4 bad (Total reversals are always 4). Also written:
   `KOUT_FLAG` (outbursts, information only) and, for Total, `KREV_SRC` (radial
   stations showing the same jump).
3. **`QCflag_combined`** = the worse of `QCflag` and `KREV_QC` 3/4; `KREV_QC` 0 or 1
   never changes the EU verdict.

Three files per product (Total, AURI, PIRA, TRI1, IZOL):

| File | Content |
|---|---|
| **A — flagged** `hfr_nadr_<p>_2021_present_qc.nc` | all original values and EU flags + `KREV_QC`, `KOUT_FLAG`, `KREV_SRC` (Total), `QCflag_combined` |
| **B — clean** `hfr_nadr_<p>_2021_present_clean.nc` | same grid and time axis; every vector with `QCflag_combined` ≥ 3 set to NaN |
| **Climatology** `hfr_nadr_<p>_climatology_seasonal.nc` | year-weighted seasonal climatology from B, for the whole period, P1 (AURI + PIRA) and P2 (all four stations) |

## Scripts

| File | Description |
|---|---|
| `scripts/qc_chain.py` | the integrated QC chain → file A |
| `scripts/krev_qc.py` | `KREV_QC` on complete and partial 3×3 windows (used by `qc_chain.py`) |
| `scripts/qc_chain_results.py` | flag statistics (whole archive, P1, P2, per year, per month) and maps from file A |
| `scripts/qc_deliver.py` | clean file B from file A |
| `scripts/climatology.py` | seasonal climatology from file B, its figures, and the table of vectors removed by `CSPD_QC` per season |
| `scripts/kout_map.py` | maps of where `KOUT_FLAG` (outbursts) occurs |
| `scripts/delivery_attrs.py` | corrected global attributes of the delivered files (helper) |
| `scripts/kernel_features.py` | WP3 kernels; here also on partial windows (`--variant partial`) |
| `scripts/kernel_clustering.py` | WP3 Isolation Forest anomaly score |
| `scripts/kernel_qc_flag.py` | WP3 kernel QC flag steps (sorting, cross-station check, codes), here for any window, complete or partial |
| `scripts/persistent_bad_cells.py`, `scripts/plot_qc_flagged_field.py` | WP3 helpers (station positions, map grid) |

The WP3 modules are included here (in the version extended for partial windows) so
that this folder runs on its own. [`kernel_qc_params.json`](kernel_qc_params.json)
holds the final WP3 parameters of the kernel test.

## 1. Set up the environment

```
conda env create -f ../environment.yml
conda activate hfr-qc
```

## 2. Get the data

The scripts read 5 netCDF files. They are **not** stored in this repo (too
large for git) — download them from the [data page](https://martacurri.github.io/hfr_got/data.html)
and place each file in the matching folder below (folder names are
case-sensitive and must match exactly, since the scripts locate everything
relative to their own path):

```
data/processed/radials/AURI/hfr_nadr_auri_2021_present_unified.nc
data/processed/radials/PIRA/hfr_nadr_pira_2021_present_unified.nc
data/processed/radials/TRI1/hfr_nadr_tri1_2021_present_unified.nc
data/processed/radials/IZOL/hfr_nadr_izol_2021_present_unified.nc
data/processed/total/hfr_nadr_total_2021_present_unified.nc
```

## 3. Run

Run from this `wp4/` folder, in this order (each step uses the files written by
the previous ones).

**Kernels and Isolation Forest scores (3×3 windows, as in WP3)**

```
python scripts/kernel_features.py --window 3                    # complete windows
python scripts/kernel_features.py --window 3 --variant partial  # complete + partial windows
python scripts/kernel_clustering.py --window 3                  # Isolation Forest scores
```

**QC chain → file A, and its results**

```
python scripts/qc_chain.py --product total      # ~2.5 min on a laptop
python scripts/qc_chain.py --product radials    # AURI, PIRA, TRI1, IZOL
python scripts/qc_chain_results.py --product total
python scripts/qc_chain_results.py --product radials
python scripts/kout_map.py
```

**Clean file B and climatology**

```
python scripts/qc_deliver.py --product total
python scripts/qc_deliver.py --product radials
python scripts/climatology.py --product total
python scripts/climatology.py --product radials
```

`qc_chain.py` and `qc_deliver.py` also accept a single station (`auri`, `pira`,
`tri1`, `izol`). IZOL data before 2023-03-01 (test period before the station's
official start) is kept in the files but not kernel-tested (`KREV_QC` 0).

## Outputs

| File | Content |
|---|---|
| `data/processed/.../hfr_nadr_<p>_2021_present_qc.nc` | file A (flagged) |
| `data/processed/.../hfr_nadr_<p>_2021_present_clean.nc` | file B (clean) |
| `data/processed/.../hfr_nadr_<p>_climatology_seasonal.nc` | seasonal climatology |
| `outputs/reports/wp4_chain/<p>_summary.{csv,md}`, `<p>_monthly.csv`, `radials_overview.{csv,md}` | flag statistics: EU bad, KREV added, combined, not tested — whole archive, P1, P2 and per year; monthly |
| `outputs/figures/wp4_chain/<p>_*.png` | maps of flagged % per cell (EU / KREV / combined, by period), EU per-test maps, KREV not-tested maps, monthly series |
| `outputs/figures/wp4_chain/total_kout_map.png`, `radials_kout_maps.png` | where `KOUT_FLAG` occurs |
| `outputs/figures/wp4_climatology/` | climatology maps (mean, variability, number of years) per product and period |
| `outputs/reports/wp4_climatology/<p>_cspd_removed_by_season.csv` | vectors removed by `CSPD_QC` per season |

Periods: P1 2021-01-01 .. 2023-02-28 (AURI + PIRA only), P2 2023-06-01 .. 2026-07-31
(all four stations); March–May 2023 is a transition and appears only in the whole-archive
results.
