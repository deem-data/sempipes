# Time-series baselines (Group E, Project 4)

Work-plan step 2 ("validate operators"): before building new operators we check how far the
**existing** `sem_gen_features` gets on time-series data, compared to non-LLM baselines.

## Setup

```bash
pixi install                      # works on win-64 and osx-arm64
pixi run python -m timeseries.datasets        # downloads + caches the 3 datasets (~4 min, once)
pixi run python -m timeseries.run_baselines --no-llm   # non-LLM baselines (~1 min)
pixi run python -m timeseries.run_baselines            # + SemPipes variants (needs SAIA key)
```

Results go to `timeseries/results/baselines.csv`; the code the LLM generated is saved to
`timeseries/results/generated_code/<task>__<variant>.py`. Re-run the scoring without new LLM calls
with `--reuse-code`.

### SAIA API key (lecture "Group Projects", slide 14 "API Keys for SemPipes projects")

1. Log in once at <https://academiccloud.de/services/chatai/> with your TU Berlin account.
2. Click **Book** at <https://kisski.gwdg.de/en/leistungen/2-02-llm-service> and fill the form
   (group leader Prof. Dr. Sebastian Schelter, FG Management of Data Science Processes, TU Berlin,
   website https://deem.berlin, "LLMs for a course project", critical data: No).
3. Once you get the key, create a file `.env` in the repo root (it is git-ignored, never commit it):

   ```
   SAIA_API_KEY=<your key>
   SAIA_API_BASE=https://chat-ai.academiccloud.de/v1
   ```

`saia_setup.py` reads these variables and configures SemPipes to use `openai/glm-5.3` (override with
`SAIA_MODEL=openai/<model>` in `.env`). Check key, available models and one test call with
`pixi run check-llm`.

## Tasks

| Task | Data | Rows (train / test) | Target | Split | Metric |
|---|---|---|---|---|---|
| weather | Open-Meteo daily, 5 cities, 2016-2024 | 12,785 / 3,650 | tomorrow's mean temperature | test = 2023+ | RMSE |
| ecg | MIT-BIH, 44 patients, first 10 min | 17,091 / 16,324 beats | abnormal beat (10% positive) | inter-patient DS1/DS2 | F1, AUC |
| stocks | Yahoo Finance, 10 S&P 500 stocks, 2015-2024 | 20,140 / 5,010 | close higher tomorrow | test = 2023+ | AUC |

Each table is in long format (one row per entity and time step, sorted). The ECG table deliberately
contains only the R-peak time and the raw beat waveform, so RR intervals have to be derived across rows.

## Variants

| Variant | What |
|---|---|
| `raw` | only the current row's raw columns |
| `manual` | ~8 hand-written pandas features (lags, rolling stats, RR intervals) |
| `tsfresh` | tsfresh over a rolling window of past values (ECG: over the beat waveform) |
| `sempipes_generic` | existing `sem_gen_features`, generic prompt |
| `sempipes_ts` | existing `sem_gen_features`, time-series prompt (per-entity, past-only, no reordering) |

Same model everywhere (`TableVectorizer` + `HistGradientBoosting`). All feature code runs inside the
skrub pipeline, i.e. separately on train and test, so every variant has the same history at the split.

For SemPipes variants we also test the generated code for **temporal correctness**: the function is run
on the full training data and on a truncated copy (first 70 % of time); any feature whose values on the
shared rows differ uses future rows (`leaking_features`, `leakage_rate`). We also check that row order
is preserved (otherwise predictions silently misalign with labels).

## Results so far (non-LLM)

| Task | raw | manual | tsfresh |
|---|---|---|---|
| weather RMSE (lower is better) | 1.878 | **1.806** | 1.885 |
| ecg AUC / F1 | 0.796 / 0.466 | **0.962 / 0.683** | 0.750 / 0.462 |
| stocks AUC | 0.499 | 0.483 | 0.499 |

Observations:
- **ECG**: cross-row (temporal) features matter enormously; RR intervals lift AUC from 0.80 to 0.96, while
  per-beat waveform statistics (tsfresh) add nothing. This is the clearest test case for whether an
  LLM operator "understands" time.
- **Weather**: modest gain from history, strong persistence already in today's values.
- **Stocks**: nothing beats chance (AUC ~0.5), as expected for next-day direction. Useful as a sanity
  check: an LLM variant that scores clearly above 0.5 is most likely leaking future information.
- **Leakage check validated**: a deliberately leaky function (`shift(-1)`, whole-column z-score) got an
  impossible weather RMSE of 0.39 and was flagged correctly; a correct one was not flagged.

## Results with SemPipes (GLM-5.3 via SAIA, 3 runs each)

| Task | raw | manual | tsfresh | sem_gen_features generic | sem_gen_features TS prompt |
|---|---|---|---|---|---|
| weather RMSE ↓ | 1.878 | **1.806** | 1.885 | 1.819 ± 0.017 | 1.834 ± 0.029 |
| ecg AUC ↑ | 0.796 | **0.962** | 0.750 | 0.839 (2 runs, **both leak**) | 0.896 ± 0.029 |
| stocks AUC | 0.499 | 0.483 | 0.499 | 0.501 | 0.506 |

- Leakage: only ECG with the generic prompt (2/2 valid runs use the *next* heartbeat, e.g. `rr_next_s`).
  With the time-series prompt: 0/9 runs leak. One generic ECG run failed with a SAIA API timeout.
- Run-to-run spread is as large as the differences between prompts on weather and stocks.
- ECG gap analysis: the LLM's RR features alone reach AUC 0.869 vs 0.950 for the manual ones. The decisive
  feature is "RR interval relative to the patient's recent rhythm": the LLM used a 4-beat baseline, the manual
  code a 10-beat one (0.854 -> 0.940 from this single feature).

## SemPipes optimizer on ECG (`python -m timeseries.optimise --task ecg --trials 8`)

MCTS, 8 trials, 5-fold CV grouped by patient on the training patients only; 31 min.

| trial | CV AUC (train patients) | test AUC (unseen patients) |
|---|---|---|
| 0 (no features) | 0.771 | 0.796 |
| 1 | 0.938 | 0.909 |
| 4 | 0.922 | **0.916** |
| 5 (best CV) | **0.959** | 0.828 |
| 6 | 0.948 | 0.906 |

- The optimizer improves its objective and all 7 candidates are leakage-free, but **the candidate it would pick
  (best CV) is the worst on new patients**: trial 5 found the longer RR baseline (11-beat median) but added
  patient-specific waveform-template features that do not transfer.
- Validation score on training patients is a poor proxy for unseen patients -> for time series the validation
  scheme (and not only the generated code) matters. Gap to manual features remains (0.916 vs 0.962).
