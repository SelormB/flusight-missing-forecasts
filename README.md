# Missing Forecasts and Surge-Time Calibration in the CDC FluSight, COVID-19 and RSV Forecast Hubs

**Author:** Selorm Buaka, PhD Student, Applied Statistics and Research Methods, University of Northern Colorado ([ORCID 0009-0005-3991-4859](https://orcid.org/0009-0005-3991-4859))

**Compute:** CU Boulder Alpine (RMACC), NVIDIA A100 GPU and 8-core CPU jobs · **Language:** Python (NumPy, pandas, PyTorch, statsmodels) · **Seed:** 100

---

## Contents

1. [Summary](#summary)
2. [Why this study](#why-this-study)
3. [Research questions](#research-questions)
4. [Main findings](#main-findings)
5. [Data](#data)
6. [Methods](#methods)
7. [Results: who goes missing, and when](#results-who-goes-missing-and-when)
8. [Results: does missingness hurt the ensemble?](#results-does-missingness-hurt-the-ensemble)
9. [Results: real-time interval rescaling for flu](#results-real-time-interval-rescaling-for-flu)
10. [Results: does it carry over to COVID-19 and RSV?](#results-does-it-carry-over-to-covid-19-and-rsv)
11. [Computation](#computation)
12. [Interpretation](#interpretation)
13. [Limitations](#limitations)
14. [Reproducing the study](#reproducing-the-study)
15. [Repository layout](#repository-layout)
16. [How to cite](#how-to-cite)
17. [References](#references)
18. [Data use](#data-use)

---

## Summary

Every week, dozens of teams submit probabilistic forecasts of influenza hospital admissions to the CDC FluSight Forecast Hub, and CDC combines them into an ensemble. Teams do not submit every week. This project began with one question: **do missing submissions, which may be missing not at random, harm the ensemble?** It ended with a different, more useful answer.

- **Missingness is informative in its timing, but it does not measurably hurt the ensemble.** Teams skip more often around epidemic peaks and holiday weeks. Even so, the median ensemble's accuracy and coverage barely change with the share of models missing. Filling missing models with their own earlier forecasts does not help.
- **The real failure is overconfidence during surges.** In weeks when national admissions rise fastest, the official flu ensemble's 95% intervals contain the outcome only 69% of the time, and its 50% intervals only 25% of the time.
- **A simple real-time fix works for flu.** Each week, the width of the ensemble's intervals is rescaled by a factor learned only from earlier weeks, separately for locations that are growing and those that are not. This improves the surge-week weighted interval score (WIS) by about 8% and raises 95% coverage from 0.69 to about 0.83. It holds when using only the data available at the time (data "vintages").
- **The fix does not carry over to COVID-19 or RSV.** Those ensembles are already close to 95% coverage. There, rescaling either does nothing or costs 2.5–3.7% in WIS.
- **The safe version is widening only** (factors 1.0–3.0, never narrowing). It keeps the full flu gain and removes the harm seen for COVID-19.

![Change in surge-week WIS from real-time rescaling, by state](results/03_surge_missing_maps/map3_widening_gain_surge.png)

---

## Why this study

- **Forecast hubs depend on volunteer teams.** Submissions come and go: teams join and leave between seasons and skip individual weeks. CDC's ensemble is the median of whichever eligible models submitted.
- **If skipping is related to the epidemic, missing forecasts are not missing at random.** For example, teams might skip when their model is struggling, which tends to happen during rapid growth. Then the ensemble could be biased exactly when it matters most.
- **Ensembles are known to struggle at turning points.** Evaluations of FluSight report that even the ensemble faces challenges during periods of rapid change (Mathis et al., 2024). It is worth separating how much of that is due to missing models and how much is overconfidence of the ensemble itself.
- **Any fix must work in real time.** A correction learned with hindsight is not usable. The fix here uses only forecasts whose outcomes were already observed, and, in the strictest version, only the data as they were reported at the time.

---

## Research questions

1. Which team models go missing, and when (epidemic phase, surge weeks, holidays, start of season)?
2. Are the models that skip surges systematically more cautious or less skilful than those that submit?
3. Does missingness change the accuracy or calibration of the median ensemble, and does filling missing models with their own earlier forecasts help?
4. During surges, is the ensemble's problem missing models or overconfidence, and can a real-time rescaling of interval width fix it?
5. Does the fix hold with real-time (vintage) data, and does it carry over to the COVID-19 and RSV forecast hubs?

---

## Main findings

1. **Skipping depends on timing.** Inside each model's active period, the submission rate was 0.919 around epidemic peaks against 0.976 during growth, and 0.934 in holiday weeks against 0.958 otherwise. In a logistic regression with model fixed effects, holiday weeks lowered the odds of submitting (odds ratio 0.39, 95% CI 0.25–0.59, excluding rounds where the hub itself dropped submissions).
2. **Skipping is not clearly tied to model quality.** The interactions of surge weeks with model caution (odds ratio 1.32 per SD, 0.72–2.41) and with skill (1.63, 0.85–3.12) were not statistically significant.
3. **Missingness does not measurably hurt the ensemble.** The median of available models scored the same as the official ensemble (WIS difference −0.52, 95% CI −1.84 to 0.88). Coverage was no worse in rounds with more models missing. Carry-forward filling did not help (WIS +0.43, −0.07 to 0.96).
4. **The ensemble is overconfident in surges.** 95% coverage was 0.95 in non-surge weeks but 0.69 in surge weeks; 50% coverage in surge weeks was 0.25.
5. **Real-time rescaling fixes flu surges.**
   - **Surge weeks:** WIS improves by 7.9% (95% CI 3.7–10.9%), and 95% coverage rises from 0.69 to 0.83 (widening only).
   - **With data as available at the time:** −7.8% (3.8–10.6%).
   - **States:** improvement in 51 of 53 locations, a median of −6.1%.
6. **It does not carry over to COVID-19 or RSV.** COVID-19 coverage was already 0.945. Widening only leaves WIS unchanged (+0.3%, −0.1 to +0.7%), while full rescaling, which can narrow intervals, made it worse (+1.3%). For RSV, coverage rises from 0.90 to 0.94, but WIS worsens by 2.5–3.7%.

---

## Data

| Source | Content | Used for |
|---|---|---|
| [CDC FluSight Forecast Hub](https://github.com/cdcepi/FluSight-forecast-hub) | 4,655 model-output files, 132 models, 95 weekly rounds (2023-10-07 to 2026-11-21), quantile forecasts of weekly influenza hospital admissions; target data with all reported versions | Steps 1–4 |
| [CDC COVID-19 Forecast Hub](https://github.com/CDCgov/covid19-forecast-hub) | official ensemble forecasts and versioned target data for COVID-19 hospital admissions | Step 4 |
| [CDC RSV Forecast Hub](https://github.com/CDCgov/rsv-forecast-hub) | official ensemble forecasts and versioned target data for RSV hospital admissions | Step 4 |
| `code/us-states.json` | US state boundaries (GeoJSON) | state maps |

**Unit of analysis.** A "cell" is one forecast round × horizon (0–3 weeks ahead) × location (50 states, DC, Puerto Rico and the US). The flu analysis has 19,604 cells with an observed outcome; 18,151,669 quantile rows were read.

**Models.** There are 126 team models; 87 are designated as eligible for the CDC ensemble. Hub-wide drop rounds, where nearly every model is missing for hub reasons, were 2023-10-07, 2025-01-25 and 2025-10-18. These are excluded in sensitivity analyses.

**Surge weeks.** A surge week is one where national admissions grew the most over the previous two weeks: the top 15% of 2-week log growth within each season. It is used only to group results, never to fit the fix.

---

## Methods

### Step 1: missingness profile (`code/01_missingness_profile.py`)

Builds the model × round submission matrix and classifies each missing entry as "before entry / after exit" or "intermittent skip" inside a model's active period. Inside active periods it reports submission rates by:
- epidemic phase (growth, peak ±2 weeks, decline);
- surge weeks;
- holiday weeks;
- the first four rounds of a season;
- whether the model submitted the previous round.

A logistic regression of submission on those factors and the season, with model fixed effects and standard errors clustered by model, is fitted with and without the hub-wide drop rounds. Location coverage (how often models skip a state) is written for mapping.

### Step 2: does missingness hurt the ensemble? (`code/02_score_gpu.py`)

For every cell, three ensembles are scored with the weighted interval score (Bracher et al., 2021) and 50/80/95% interval coverage:

| Ensemble | Definition |
|---|---|
| official | the published `FluSight-ensemble` |
| available | quantile-wise median of the designated team models that submitted |
| filled | the same median after replacing each missing designated model with its own most recent earlier forecast for the same target week and location (no future information) |

Results are grouped by surge week, epidemic phase and tertile of the share of active models missing. 95% intervals come from a block bootstrap over forecast rounds (10,000 resamples), which keeps all forecasts made in the same week together.

### Step 3: who skips surges, real-time rescaling, maps (`code/03_surge_missing_maps.py`)

- **Model profiles.** For each designated model, "caution" is the log width of its 95% interval relative to the ensemble in the same cell, and "skill" is its log WIS relative to the ensemble (higher = worse). Both are standardised.
- **Who skips surges.** A logistic regression (and a linear probability model) of submission on surge week and its interactions with caution and skill, inside active periods, with model fixed effects.
- **Real-time rescaling.** Each quantile is moved toward or away from the median: q′ = median + s·(q − median). The factor s is learned separately for growing cells (a location's own 2-week log growth before the forecast date > 0.10) and not-growing cells. For each round it is chosen as the value that minimises mean WIS over cells whose outcome was already observed before that round. At least 200 such cells are required; otherwise s = 1. The grid is 0.40–3.00 in steps of 0.05, so factors below 1 narrow the intervals.
- **Maps.** State-level results are written to a GeoJSON file for QGIS and drawn as PNG maps.

### Step 4: real time, and three diseases (`code/04_realtime_multihub.py`)

The step 3 rescaling is applied to the official ensemble of each hub, under two protocols:

| Protocol | Growth and training outcomes come from |
|---|---|
| final | the final, revised data (as in step 3) |
| vintage | the version of the data published on or before each forecast date: what a forecaster would actually have had |

Every protocol is scored against the final data. Two factor grids are compared:

| Version | Factors | Can narrow intervals? |
|---|---|---|
| rescaling | 0.40–3.00 | yes |
| widening only | 1.00–3.00 | no |

The block bootstrap over rounds (10,000 resamples) gives intervals for the change in WIS and for coverage before and after.

---

## Results: who goes missing, and when

![Submission matrix: 126 team models by round](results/01_profile/fig2_submission_matrix.png)

### Submissions by season (`results/01_profile/table1_overview.csv`, `table2_missing_type_by_season.csv`)

| Season | Rounds | Model-rounds submitted | Intermittent skips (% of active model-rounds) |
|---|---|---|---|
| 2023–24 | 31 | 935 | 4.3% |
| 2024–25 | 28 | 1,067 | 7.4% |
| 2025–26 | 29 | 1,266 | 2.5% |
| 2026–27 (to Nov 21) | 7 | 439 | 2.9% |

Most missing entries are models that had not yet joined or had already left. Skips inside a model's active period are a small share.

### Submission rate inside active periods (`table3_submit_rate_active_periods.csv`)

| Factor | Level | Submission rate (SE) | Model-rounds |
|---|---|---|---|
| Epidemic phase | growth | 0.976 (0.005) | 942 |
| | peak (±2 weeks) | **0.919** (0.009) | 911 |
| | decline | 0.963 (0.004) | 2,027 |
| Surge week | no / yes | 0.954 / 0.960 | 3,049 / 831 |
| Holiday week | no / yes | 0.958 / **0.934** | 3,532 / 348 |
| Submitted last round | no / yes | **0.881** / 0.961 | 311 / 3,492 |

### Logistic regression of submission (`table4_logit_*.csv`; odds ratios, 95% CI)

| Term | All rounds (2,867 model-rounds, 63 models) | Excluding hub-wide drops (2,324, 52 models) |
|---|---|---|
| Peak vs growth | **0.22** (0.09–0.55) | 0.44 (0.16–1.23) |
| Decline vs growth | 0.58 (0.24–1.40) | 0.38 (0.14–1.00) |
| Surge week | 1.34 (0.80–2.23) | 0.85 (0.44–1.62) |
| Holiday week | **0.58** (0.39–0.86) | **0.39** (0.25–0.59) |
| Submitted last round | 1.19 (0.65–2.18) | 1.59 (0.83–3.05) |

Holiday weeks robustly lower submission. The peak effect is driven partly by hub-wide drop rounds.

### Do cautious or weaker models skip surges? (`results/03_surge_missing_maps/table9*.csv`)

In 2,103 model-rounds from 42 models (odds ratios per 1 SD):

| Term | Odds ratio | 95% CI |
|---|---|---|
| Surge week | 1.42 | 0.69–2.93 |
| Surge × caution | 1.32 | 0.72–2.41 |
| Surge × skill (higher = worse) | 1.63 | 0.85–3.12 |

The linear probability model gives a skill interaction of +0.023 (p = 0.075). There is no clear evidence that the models missing during surges are systematically different, so the missingness looks informative in its **timing** rather than in **which models** go missing.

**Location coverage** (`results/01_profile/table5_location_coverage_for_QGIS.csv`): models covered Puerto Rico in 72% of model-rounds and DC in 86%, against 89–95% for the states. Across states, the share of models missing in surge rounds was unrelated to the ensemble's surge-week coverage (Spearman ρ = 0.06, p = 0.65).

---

## Results: does missingness hurt the ensemble?

`results/02_scores/table6_ensemble_scores_bootstrap.csv` (19,604 cells; 95% bootstrap intervals)

![Ensemble 95% coverage by share of models missing and by surge week](results/02_scores/fig4_coverage_by_missingness.png)

*In this figure the last two groups are non-surge weeks ("False") and surge weeks ("True").*

| Group | Cells | WIS official | WIS available | WIS filled | 95% coverage (official) |
|---|---|---|---|---|---|
| All weeks | 18,968 | 111.95 | 111.43 | 111.86 | 0.888 |
| Non-surge weeks | 14,569 | 73.51 | 73.56 | 73.77 | 0.948 |
| **Surge weeks** | 4,399 | 239.28 | 236.84 | 238.00 | **0.689** |
| Growth phase | 5,300 | 194.74 | 192.84 | 193.50 | 0.752 |
| Peak phase | 3,286 | 218.14 | 219.43 | 220.76 | 0.822 |
| Decline phase | 10,382 | 36.08 | 35.68 | 35.71 | 0.978 |
| Low share missing | 7,414 | 102.82 | 101.93 | 101.87 | 0.880 |
| Middle share missing | 5,936 | 144.83 | 143.83 | 144.64 | 0.870 |
| High share missing | 5,618 | 89.25 | 89.73 | 90.39 | 0.917 |

**Differences (all weeks):**
- available − official: −0.52 (−1.84, 0.88);
- filled − available: +0.43 (−0.07, 0.96);
- in the middle tertile of missingness, filling made the ensemble slightly *worse*: +0.81 (0.09, 1.62).

In surge weeks the 50% intervals covered only 0.25 of outcomes and the 80% intervals 0.48.

**Conclusion:** the median ensemble is robust to which models are missing. Its weakness is overconfidence during rapid growth, which has nothing to do with missing models.

---

## Results: real-time interval rescaling for flu

### Step 3: rescaling, final data (`results/03_surge_missing_maps/table10_realtime_widening.csv`)

| Group | Cells | WIS change | 95% coverage before → after |
|---|---|---|---|
| All weeks | 18,120 | −3.9% (−7.2, +0.4) | 0.884 → 0.914 |
| **Surge weeks** | 4,399 | **−8.2% (−11.0, −4.3)** | **0.689 → 0.817** |
| Non-surge weeks | 13,721 | +0.3% (−5.6, +8.2) | 0.947 → 0.945 |
| Growing cells | 7,676 | −4.9% (−8.9, +0.9) | 0.778 → 0.904 |

The median learned factor was 2.00 for growing cells and 0.80 for not-growing cells: intervals are doubled in width during growth and slightly narrowed otherwise.

**By state** (`table11_state_results.csv`, `map3_widening_gain_surge.png`): surge-week WIS improved in 51 of 53 locations, with a median change of −6.1%. It ranged from −11.6% (Wisconsin) to +4.9% (Washington); Hawaii was +0.5%.

### Step 4: real-time data, rescaling vs widening only (flu; `results/04_realtime_multihub*/flu_table12_realtime_widening.csv`)

| Protocol, weeks | Rescaling (0.40–3.00): WIS change, coverage | **Widening only (1.00–3.00)**: WIS change, coverage |
|---|---|---|
| Final, all | −3.7% (−7.0, +1.0); 0.887 → 0.915 | −3.4% (−6.9, +1.3); 0.887 → **0.941** |
| Final, surge | −7.8% (−10.8, −3.5); 0.693 → 0.818 | **−7.9% (−10.9, −3.7); 0.693 → 0.832** |
| Final, non-surge | +0.2% (−5.6, +8.2); 0.946 → 0.945 | +0.8% (−5.3, +9.0); 0.946 → 0.974 |
| Vintage, all | −3.9% (−7.0, +0.5); 0.887 → 0.910 | −3.7% (−6.9, +0.8); 0.887 → 0.938 |
| Vintage, surge | −7.6% (−10.4, −3.7); 0.693 → 0.811 | **−7.8% (−10.6, −3.8); 0.693 → 0.827** |

86 rounds, 17,900 cells. The gain survives the switch to real-time data, and widening only is at least as good as rescaling. In non-surge weeks, widening only slightly over-covers (0.974), with no clear change in WIS.

---

## Results: does it carry over to COVID-19 and RSV?

Official ensembles `CovidHub-ensemble` (92 rounds, ~19,000 cells) and `RSVHub-ensemble` (33 rounds, 6,678 cells). Full tables: `results/04_realtime_multihub*/covid_table12_realtime_widening.csv`, `rsv_table12_realtime_widening.csv`.

### COVID-19

| Protocol, weeks | 95% coverage, official | Rescaling: WIS change; coverage | Widening only: WIS change; coverage |
|---|---|---|---|
| Final, all | 0.945 | +0.3% (−0.8, +1.4); **0.908** | +0.3% (−0.2, +0.9); 0.957 |
| Final, surge | 0.910 | +1.5% (−0.5, +3.2); 0.893 | 0.0% (−1.1, +1.0); 0.929 |
| Vintage, all | 0.945 | **+1.3% (+0.0, +2.6)**; 0.908 | +0.3% (−0.1, +0.7); 0.953 |
| Vintage, surge | 0.915 | **+3.3% (+0.5, +6.6)**; 0.880 | +0.2% (−0.5, +0.8); 0.925 |

### RSV

| Protocol, weeks | 95% coverage, official | Rescaling: WIS change; coverage | Widening only: WIS change; coverage |
|---|---|---|---|
| Final, all | 0.903 | **+3.4% (+0.2, +8.0)**; 0.946 | +3.2% (−0.0, +7.8); 0.947 |
| Final, surge | 0.965 | **+2.4% (+0.0, +7.0)**; 0.977 | **+2.4% (+0.0, +7.0)**; 0.978 |
| Vintage, all | 0.903 | **+3.7% (+1.4, +6.4)**; 0.935 | **+2.5% (+0.4, +5.6)**; 0.940 |
| Vintage, surge | 0.965 | +0.8% (+0.4, +2.8); 0.960 | +0.5% (0.0, +2.8); 0.966 |

**COVID-19:** the official ensemble was already well calibrated, so there was nothing to fix. Rescaling learned to narrow intervals, which lowered coverage to 0.91 and worsened WIS. Widening only leaves the forecasts essentially unchanged, which is the correct behaviour.

**RSV:** coverage rises toward 95%, but at a cost of 2.5–3.7% in WIS. RSV surges were already over-covered (0.965). With only 33 rounds, the RSV results are the least certain.

---

## Computation

| Task | Time |
|---|---|
| Read 4,655 hub files, 18.2 million quantile rows (8 CPU worker processes) | 6–11 min (first run; later runs use a one-file parquet cache) |
| Score 750,753 forecasts and 19,604 ensembles (A100 GPU, PyTorch) | 3.3 s |
| Bootstrap, 10,000 resamples × 9 groups (GPU, as one matrix product) | 4.6 s |
| Rescaling grid (53 factors × 19,604 cells) and real-time fitting (GPU) | 2.2 s |
| Step 4, all three hubs (GPU) | about 4 min, mostly reading files |

All scoring and bootstrapping is vectorised on the GPU. A CPU-only run uses the same code (PyTorch falls back to the CPU); no formal CPU-vs-GPU benchmark was run for this project, so no speed-up is claimed.

---

## Interpretation

- **The original hypothesis was not supported, and that is a result.** Missing submissions are informative about *when* they happen (holidays, peaks), but the median ensemble absorbs them. Filling in missing models does not help and can slightly hurt. For hub operators, chasing missing submissions is not where accuracy is lost.
- **Calibration during growth is where accuracy is lost.** The flu ensemble's intervals are far too narrow in surge weeks: a nominal 95% interval behaves like a 69% interval. A post-hoc rescaling learned from past weeks, applied separately to growing locations, recovers much of this: about 8% better WIS in surges, in real time and across nearly every state.
- **The fix should be targeted, not universal.** It helps where the ensemble under-covers (flu surges) and does nothing or harms where it does not (COVID-19, RSV). Widening only is the better default: it cannot lower coverage, it keeps the whole flu gain, and it is neutral for COVID-19. A practical rule is to widen only when recent coverage in growing locations has been below target.
- **This is not causal.** The regressions describe who submits when; they do not show why. The rescaling results are out-of-sample forecast evaluations, not effects of an intervention.

---

## Limitations

- **The hubs change every week.** These results use the hubs as cloned in late November 2026. New rounds and data revisions will change the numbers. `code/00_get_data.sh` prints the commit used, so reruns can be pinned.
- **Few rounds for RSV** (33) and only about three seasons for flu, so seasonal differences cannot be separated well.
- **The surge flag uses the final data.** It groups results only and is not used to fit the fix, but it is still defined with hindsight.
- **"Growing" uses a fixed threshold** (2-week log growth > 0.10), and the factor is learned for two groups only. Finer grouping, by horizon or location, may help or may overfit.
- **The rescaling is symmetric around the median.** It cannot fix intervals that are shifted rather than too narrow.
- **The model-quality analysis has few events:** only 17 surge model-rounds were missing among active models with profiles, so the caution and skill interactions have wide intervals.
- **The convergence warning in the step 3 logistic regression** (many model fixed effects) is why the linear probability model is also reported. Both agree.

---

## Reproducing the study

The scripts are written for CU Boulder Alpine (`acpu` and `aa100` partitions). On another cluster, change the `#SBATCH` account, partition, QoS and GPU lines, and the `/projects` and `/scratch` paths.

1. **Create the environment:**
   ```
   conda env create -p /projects/$USER/flusight/envs/flu -f environment.yml
   ```
2. **Download the hubs** (prints the commit of each): `bash code/00_get_data.sh`
3. **Run the steps in order:**

| Step | Command | Output |
|---|---|---|
| 1 | `sbatch code/01_profile.sh` | `results/01_profile/` |
| 2 | `sbatch code/02_score_gpu.sh` | `results/02_scores/` |
| 3 | `sbatch code/03_surge_missing_maps.sh` | `results/03_surge_missing_maps/` |
| 4 | `sbatch code/04_realtime_multihub.sh` | `results/04_realtime_multihub/` (rescaling) |
| 4b | `sbatch code/04_realtime_multihub.sh 1.0` | `results/04_realtime_multihub_widen_only/` (widening only) |

The seed is fixed at 100 for the bootstrap.

---

## Repository layout

| Path | Contents |
|---|---|
| `code/flu_common.py` | shared helpers: reading hub files in parallel, the parquet cache, truth data, designated models, seasons |
| `code/00_get_data.sh` | downloads the three hubs |
| `code/01_missingness_profile.py`, `01_profile.sh` | step 1: submission matrix, missingness types, rates, logistic regression, location coverage |
| `code/02_score_gpu.py`, `02_score_gpu.sh` | step 2: WIS and coverage of official, available and filled ensembles; GPU bootstrap |
| `code/03_surge_missing_maps.py`, `03_surge_missing_maps.sh` | step 3: model caution and skill, who skips surges, real-time rescaling, state GeoJSON and maps |
| `code/04_realtime_multihub.py`, `04_realtime_multihub.sh` | step 4: final vs vintage protocols for flu, COVID-19 and RSV; rescaling or widening only |
| `code/us-states.json` | state boundaries for the maps |
| `results/01_profile/` | tables 1–5, submission matrix and rate figures, per model-round data |
| `results/02_scores/` | table 6 and per-cell scores |
| `results/03_surge_missing_maps/` | tables 7–11, per-cell rescaling results, GeoJSON for QGIS, three state maps |
| `results/04_realtime_multihub/` | table 12 for each disease, rescaling; per-cell results for both protocols |
| `results/04_realtime_multihub_widen_only/` | the same with widening only |
| `environment.yml` | Python environment |

---

## How to cite

Citation metadata are in [`CITATION.cff`](CITATION.cff).

> Buaka, S. (2026). *Missing forecasts and surge-time interval rescaling in the CDC FluSight, COVID-19 and RSV forecast hubs* [Computer software]. https://github.com/SelormBuaka/flusight-missing-forecasts

---

## References

1. Bracher, J., Ray, E. L., Gneiting, T., & Reich, N. G. (2021). Evaluating epidemic forecasts in an interval format. *PLOS Computational Biology*, 17(2), e1008618. https://doi.org/10.1371/journal.pcbi.1008618
2. Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
3. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
4. Mathis, S. M., Webber, A. E., León, T. M., et al. (2024). Evaluation of FluSight influenza forecasting in the 2021–22 and 2022–23 seasons with a new target laboratory-confirmed influenza hospitalizations. *Nature Communications*, 15, 6289. https://doi.org/10.1038/s41467-024-50601-9
5. Ray, E. L., Brooks, L. C., Bien, J., et al. (2023). Comparing trained and untrained probabilistic ensemble forecasts of COVID-19 cases and deaths in the United States. *International Journal of Forecasting*, 39(3), 1366–1383. https://doi.org/10.1016/j.ijforecast.2022.06.005

Data: CDC FluSight Forecast Hub (https://github.com/cdcepi/FluSight-forecast-hub), CDC COVID-19 Forecast Hub (https://github.com/CDCgov/covid19-forecast-hub), CDC RSV Forecast Hub (https://github.com/CDCgov/rsv-forecast-hub).

---

## Data use

All forecasts and target data come from the public CDC forecast hub repositories. The FluSight hub asks anyone using its data for research or publications to contact flusight@cdc.gov about attribution of the source forecasts; that applies to any publication built on these results. Forecasts are contributed by the participating teams; they are not official CDC forecasts. This repository contains derived results (scores, coverage, regression tables, maps) and the code to reproduce them, not copies of the hubs.
