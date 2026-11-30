# HF radar surface currents, Gulf of Trieste — usage notes (Total + radials, 2021–2026)

For the HFR teams at ARSO, OGS and ARPA. These notes describe the quality-controlled datasets (Total and radials) produced in
WP4 of the HFR Gulf of Trieste QC project: what the files contain, which one to use, what the flags mean, and what to
keep in mind.

## The three files

| File | What it is | Use it when |
|---|---|---|
| **A — flagged** `hfr_nadr_total_2021_present_qc.nc` (~330 MB) | All original values and EU HFR Node flags, plus the new kernel flag `KREV_QC` and the overall `QCflag_combined`. Nothing removed. | You want to decide yourself which vectors to keep (e.g. keep strong Bora currents that `CSPD_QC` rejects). |
| **B — clean** `hfr_nadr_total_2021_present_clean.nc` (~250 MB) | Same grid and time axis; every vector with `QCflag_combined` ≥ 3 is set to NaN in `EWCT`, `NSCT`, `UACC`, `VACC`, `GDOP`. `QCflag_combined` is kept. | You want good data ready to use (model comparison, statistics). |
| **Climatology** `hfr_nadr_total_climatology_seasonal.nc` (~1 MB) | Seasonal means and variability per cell, computed from B, for the whole period and for two station periods. | You want the typical seasonal current field. |

Period: 2021-01-01 00:00 to 2026-07-31 23:30 UTC, every 30 min (97,824 time steps), regular grid of 20 × 22 cells
(latitude × longitude), one depth level (surface). Velocities in m/s.

In file B, 2,177,962 vectors were removed and 9,017,741 remain. A NaN velocity with `QCflag_combined` = 4 means
*removed by QC*; a NaN velocity with NaN flag means *no data* from the radars.

## Flags

All flags use the EU HFR Node / OceanSITES scale: 0 no QC, 1 good, 2 probably good, 3 probably bad, 4 bad, 9 missing.

| Variable | File | Meaning |
|---|---|---|
| `VART_QC`, `CSPD_QC`, `DDNS_QC`, `GDOP_QC`, `POSITION_QC`, `QCflag` | A | EU HFR Node tests and their overall flag, unchanged (variance ≤ 1.0 m²/s², speed ≤ 1.0 m/s, ≥ 3 contributing radials, GDOP ≤ 2.0). In this archive only `CSPD_QC` and `GDOP_QC` ever flag. |
| `KREV_QC` | A | New kernel test: neighbouring vectors pointing in opposite directions (reversals) inside data the EU tests passed. 0 = not tested, 1 good, 4 bad (3 does not occur for Total). |
| `KOUT_FLAG` | A | Experimental, information only: the cell was in a window picked as an *outburst* (no reversal). Not a quality verdict; see *Outbursts* below. |
| `KREV_SRC` | A | Which radial stations show the same jump (AURI 1, PIRA 2, TRI1 4, IZOL 8; sum of bits). |
| `QCflag_combined` | A, B | Overall verdict: the EU `QCflag`, made worse where `KREV_QC` is 3 or 4. `KREV_QC` 0 or 1 never changes it. |

**Order of the tests:** EU HFR Node tests first, then `KREV_QC` on the vectors that passed them, then the combination.
**Flag only:** no value was corrected or moved; file A has every original value.

## Outbursts (`KOUT_FLAG`, experimental)

- **Not an error, not removed.** Outburst values stay good (`KREV_QC` 1, `QCflag_combined` unchanged), so they are
  kept in file B and in the climatology. Only cells that also lie in an overlapping *reversal* window are bad
  (`KREV_QC` 4) and removed in B.
- **Experimental, so only in file A.** The flag comes from the new WP4 kernel test and has not been validated as a
  physical classification. It is offered as information: **you decide** whether to use it, e.g. to mark Bora
  events in a map, to study them separately, or to exclude them from a calm-conditions statistic.
- **Colour.** In the project figures outbursts are shown in **green** (`#2ca02c`); the variable carries this as the
  attribute `suggested_plot_colour`.
- **Radials:** `KOUT_FLAG` = 1 marks outbursts **and** reversals confirmed as real by ≥ 2 other stations (see
  *Radial stations*).
- **Where:** 1.86 % of good Total values (169,197), up to 10 % per cell at the west open-sea edge (cells seen by TRI1 + IZOL only, see
  *Known limitations*).

```python
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

a = xr.open_dataset("hfr_nadr_total_2021_present_qc.nc")
f = a.sel(time="2024-03-05T15:00").squeeze("depth")
good = f.QCflag_combined <= 2                      # good data (outbursts included)
plt.quiver(f.longitude, f.latitude, f.EWCT.where(good), f.NSCT.where(good))

dlon = float(np.diff(f.longitude)[0]); dlat = float(np.diff(f.latitude)[0])
for i, j in zip(*np.nonzero(f.KOUT_FLAG.values == 1)):   # outburst cells -> green outline
    plt.gca().add_patch(Rectangle((f.longitude[j] - dlon / 2, f.latitude[i] - dlat / 2), dlon, dlat,
                                  fill=False, edgecolor="#2ca02c", linewidth=1.5))
plt.title("2024-03-05 15:00 UTC, green = outburst (KOUT_FLAG 1)")
plt.show()

# Your choice: e.g. keep all good data but exclude outbursts
u_no_outbursts = a.EWCT.where((a.QCflag_combined <= 2) & (a.KOUT_FLAG == 0))
```

## Climatology method

- Seasons: winter DJF (December of the previous year + January + February), spring MAM, summer JJA, autumn SON.
- **Every year weighs the same.** For each cell, the quantity is first computed for each season of each year
  (e.g. summer 2022). A season-year counts only if that cell has data in at least 10 % of its half-hours. The
  climatology is the plain average of the counting years, and it is given only if at least 2 years count
  (`n_years`); otherwise NaN.
- Quantities (dims `period` × `season` × `latitude` × `longitude`):
  - `u_mean`, `v_mean` — the mean current vector; `speed_of_mean` its length;
  - `speed_mean` — the mean current speed (always ≥ `speed_of_mean`, because currents that turn cancel in the mean
    vector but not in the speed);
  - `*_std_within` — typical variability *inside* a season (mean over years of the within-season standard deviation);
  - `*_std_interannual` — how much the same season differs *between years* (standard deviation of the yearly means);
  - `n_years`, `coverage_mean`.
- `period`: `all` (whole archive), `P1` 2021-01-01..2023-02-28 (AURI + PIRA only), `P2` 2023-06-01..2026-07-31
  (all four stations). March–May 2023 is a transition and is only in `all`.
- **Partial seasons:** winter 2021 has only January and February (the archive starts in January 2021), and summer
  2026 has only June and July (the archive ends on 31 July 2026). If they reach 10 % coverage they count as a full
  year with the same weight as the others.
- **Check `n_years` before trusting the year-to-year variability.** `*_std_interannual` from only 2 years is just
  |a − b| / √2 and is very noisy. This is the case for all cells in P1 spring, summer and autumn, and for about 70 %
  of the cells in P2 winter and spring (50 % in P2 autumn). The means are more robust, but they too rest on few years in P1 and P2.
- The per-season-year values of the whole archive are also in the file (`*_by_year`, with `sy_season`, `sy_year`),
  so you can recompute anything yourself.

## Known limitations — please read

- **Strong currents removed by `CSPD_QC`.** The EU speed test (1.0 m/s) also removes genuine extreme currents,
  e.g. during strong Bora (in one Christmas 2025 storm, 66.7 % of the vectors were flagged). File B and the
  climatology therefore slightly under-represent the strongest currents. Removed by `CSPD_QC` (whole archive): 0.31 %
  of winter vectors, 0.28 % spring, 0.17 % summer, 0.23 % autumn
  (`outputs/reports/wp4_climatology/total_cspd_removed_by_season.csv`, written by `scripts/climatology.py`). If you study extremes, use file A and keep
  `CSPD_QC` = 4 vectors that pass the other tests (example below).
- **Coast and coverage edge (partial windows).** The kernel test also uses incomplete 3 × 3 blocks: each half of
  a kernel is averaged over the cells that have good data. Almost every good vector is therefore tested
  (`KREV_QC` = 0 for 0.11 % of EU-good vectors; with complete blocks only it would be 12.95 %). A vector stays
  untested only if no 3 × 3 block around it has good data in both halves of a kernel.
- **West open-sea edge.** Cells at the western edge are often covered only by TRI1 and IZOL, whose beams are nearly
  parallel there. Most `KREV_QC` flags (and most of its false alarms) are there, and the strong mean currents in
  that area in the climatology (P2, summer/autumn) should be used with care.
- **Station configuration changes.** Until February 2023 only AURI and PIRA fed the Total product; the east-central
  gulf then had poor geometry (large `GDOP_QC` block). Results for P1 and P2 differ for this reason (e.g. EU-bad share
  33.0 % in P1 vs 11.5 % in P2), not only because of the ocean.
- **How good is `KREV_QC`?** Checked by hand (all flagged fields of the complete-window test, a sample of 1,300
  unflagged fields, and a re-check of every area added by the partial windows): 91 % of its flags are real errors (precision), but it finds only about
  11 % of all errors (recall). Radials: 84 % precision, 34 % recall. It adds a careful, small set of flags; it does
  not clean everything.
- **Archive start.** The archive starts in January 2021 (no earlier Total data in this delivery).
- **Metadata.** The time coverage, dates, `id` and `history` attributes were corrected for the whole archive; the
  values inherited from the first monthly source file are kept as `source_*` attributes.

## Reading the files

**Python (xarray)**

```python
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Clean file: ready to use
b = xr.open_dataset("hfr_nadr_total_2021_present_clean.nc")
f = b.sel(time="2024-03-10T12:00").squeeze("depth")
plt.quiver(f.longitude, f.latitude, f.EWCT, f.NSCT)
plt.title("2024-03-10 12:00 UTC, clean")
plt.show()

# Flagged file: build your own selection, e.g. keep strong currents rejected only by the speed test
a = xr.open_dataset("hfr_nadr_total_2021_present_qc.nc")
keep = (a.QCflag_combined <= 2) | ((a.CSPD_QC == 4) & (a.GDOP_QC <= 2) & (a.KREV_QC <= 1))
u_mine = a.EWCT.where(keep)

# Climatology: winter mean current, whole period
c = xr.open_dataset("hfr_nadr_total_climatology_seasonal.nc")
w = c.sel(period="all", season="DJF")
plt.quiver(c.longitude, c.latitude, w.u_mean, w.v_mean)
plt.show()
```

**MATLAB**

```matlab
% Clean file. Note: MATLAB returns the dimensions in reverse order: (longitude, latitude, depth, time)
f   = 'hfr_nadr_total_2021_present_clean.nc';
lon = ncread(f, 'longitude');  lat = ncread(f, 'latitude');
t   = datetime(1970,1,1) + seconds(ncread(f, 'time'));
k   = find(t == datetime(2024,3,10,12,0,0));
u   = ncread(f, 'EWCT', [1 1 1 k], [Inf Inf 1 1]);
v   = ncread(f, 'NSCT', [1 1 1 k], [Inf Inf 1 1]);
quiver(lon, lat, squeeze(u)', squeeze(v)');

% Climatology: dims (longitude, latitude, season, period); season 1..4 = DJF, MAM, JJA, SON; period 1..3 = all, P1, P2
c  = 'hfr_nadr_total_climatology_seasonal.nc';
um = ncread(c, 'u_mean');  vm = ncread(c, 'v_mean');
quiver(lon, lat, um(:,:,1,1)', vm(:,:,1,1)');   % winter, whole period
```

## Radial stations (AURI, PIRA, TRI1, IZOL)

The same procedure was applied to the four radial stations. Per station `<S>` / `<s>` (e.g. `AURI`
/ `auri`) there are three files, as for Total:

| File | Content |
|---|---|
| **A — flagged** `hfr_nadr_<s>_2021_present_qc.nc` | All original values and EU flags + `KREV_QC`, `KOUT_FLAG`, `QCflag_combined`. |
| **B — clean** `hfr_nadr_<s>_2021_present_clean.nc` | Vectors with `QCflag_combined` ≥ 3 set to NaN in `RDVA`, `DRVA`, `EWCT`, `NSCT`, `HCSS`, `EACC`. |
| **Climatology** `hfr_nadr_<s>_climatology_seasonal.nc` | Seasonal radial-velocity climatology from B (all / P1 / P2). |

| Station | Time axis | Time steps | A (MB) | B (MB) | Removed in B | Kept in B |
|---|---|---|---|---|---|---|
| AURI | 2021-01-01 .. 2026-07-31 | 97,824 | ~385 | ~355 | 144,037 | 11,317,119 |
| PIRA | 2021-01-01 .. 2026-07-31 | 97,824 | ~350 | ~305 | 159,427 | 8,639,390 |
| TRI1 | 2023-06-01 .. 2026-07-27 | 55,315 | ~190 | ~170 | 425,884 | 5,683,227 |
| IZOL | 2022-10-22 .. 2026-07-31 | 66,192 | ~345 | ~250 | 1,999,683 | 8,956,546 |

**Variables.** `RDVA` = radial velocity, the component of the current along the line to the station, **positive =
away from the station**, negative = towards it (m/s). `DRVA` = direction of that line (degrees true, away from the
station). `EWCT`, `NSCT` = east/north parts of the radial vector (not a full current). `HCSS` = variance, `EACC` =
accuracy of the radial velocity.

**EU tests (radials):** `OWTR_QC`, `CSPD_QC`, `VART_QC`, `MDFL_QC`, `AVRB_QC`, `RDCT_QC`, `POSITION_QC` and `QCflag`
(bad if any test fails). `RDCT_QC` (radial count) judges a whole scan at once: if a scan has too few vectors, every
cell of that scan is bad. Those cells are EU-bad, so `KREV_QC` never tests them (same rule as Total: the kernel test
only looks at data the EU tests passed).

**`KREV_QC` for radials** has all four codes. A reversal found at one station is checked against the other three
stations at the same time and place:

| Other stations | `KREV_QC` | `KOUT_FLAG` |
|---|---|---|
| ≥ 2 show the same jump → a real feature (e.g. a front) | 1 (good) | 1 |
| exactly 1 shows it, or none has data → cannot decide | 3 (probably bad) | 0 |
| none shows it and at least one is smooth there → an error of this station | 4 (bad) | 0 |
| outburst (no reversal) | 1 | 1 |

`KREV_SRC` exists only in the Total files. 3 counts as bad (removed in B).

**IZOL test period (2022-10-22 .. 2023-02-28)** is kept like any other data (EU QC applies, so B and the climatology
use it), but it is **not kernel-tested** (`KREV_QC` = 0): the WP3 kernel models were built from IZOL's official start
2023-03-01.

**Climatology (radials).** Same year weighting and rules as Total (season-year coverage ≥ 10 %, ≥ 2 qualifying
years). Variables: `rdva_mean` (signed mean, + away from the station), `rdva_abs_mean` (mean |RDVA|, the typical
strength along the line), `rdva_std_within`, `rdva_std_interannual`, `n_years`, `coverage_mean`, plus per-season-year
values (`*_by_year`). **A radial map shows only the flow along the line to that station; flow across that line is
invisible, so a small mean RDVA does not mean weak currents.** Combine stations (or use Total) for full currents.

**Periods.** P1 (2021-01 .. 2023-02) had only AURI and PIRA; TRI1 and IZOL have no P1 climatology (IZOL's test-period
months count in `all`).

**Known data gaps (affect the climatology):**
- **TRI1** has almost no usable data from December 2024 to July 2026 (coverage < 2 %). Its climatology therefore
  has values only for summer (JJA) and autumn (SON), from 2 years each; winter and spring have only 1 year and stay
  empty.
- **IZOL** is nearly all flagged bad (EU, mostly `RDCT_QC`) from spring 2025 to spring 2026; its P2 spring (MAM)
  climatology is empty, and the `all` spring values rest on 2023 and 2024.

**Reading a radial file (Python):**

```python
import xarray as xr
import matplotlib.pyplot as plt

b = xr.open_dataset("hfr_nadr_auri_2021_present_clean.nc")
f = b.sel(time="2024-03-10T12:00").squeeze("depth")
f.RDVA.plot(cmap="RdBu_r", center=0)          # red = away from AURI, blue = towards
plt.show()

c = xr.open_dataset("hfr_nadr_auri_climatology_seasonal.nc")
c.rdva_mean.sel(period="all", season="DJF").plot(cmap="RdBu_r", center=0)
plt.show()
```

MATLAB works as for Total (`ncread(f, 'RDVA', [1 1 1 k], [Inf Inf 1 1])`; dimensions in reverse order).

## CSV

The data are delivered as NetCDF only. A CSV version can be produced on request.

## Acknowledgement and data policy (from the source data)

- *Acknowledgement:* "The HF Radar Network network has been designed, implemented and managed through the efforts of
  OGS-Trieste, ARPA FVG, NIB-Slovenia and ARSO-Slovenia."
- *Citation:* "These data were collected and made freely available by the EuroGOOS European HFR Node. These data was
  collected and made freely available by OGS, ARPA FVG, NIB and ARSO and the programs that contribute to it. Data is
  processed by OGS, ARPA FVG, NIB and ARSO."
- *Distribution:* public and free of charge; users assume all risk; the citation must be displayed in any publication
  or product using the data; contact the PI before any commercial use. Licence: SeaDataNet data policy.
- QC reference: Recommendation Report 2 on improved common procedures for HFR QC analysis,
  https://dx.doi.org/10.25607/OBP-944.
