# Robust zero-shot time series forecasting: latent-history estimation

Anjaneya Pant · Rutgers University · MS Data Science capstone · December 2026

## Research scope and experimental design

This capstone extends the author's [Chronos course reproduction](https://github.com/anjaneyapant/chronos-reproduction) by investigating forecasting robustness under historical observation contamination. The four inference-time methods are evaluated through paired, controlled simulations with frozen checkpoints. All 3,920 evaluation records in this repository come from the dedicated inference runs. The design is exploratory, not preregistered; fixed seeds are used for computational reproducibility, not an independent statistical replication. The method does not deliberately withhold finite measurements.

| Study | Datasets | Series per dataset | Checkpoints | Methods | Evaluation rows |
|---|---:|---:|---:|---|---:|
| Main | 5 | 8 | Public | Raw, linear, impute, smooth | 2,720 |
| Checkpoint comparison | 5 | 4 | Public, real-derived, mixed, synthetic-only | Raw, impute, smooth | 1,200 |

Each case uses 40 forecasts. Main: four mechanisms at two severities, two independent corruption draws, and one no-injection control. Checkpoint comparison: high severity only, one corruption draw, same control. The two studies overlap in 11 series; treat the experiments separately. The rows and forecast trajectories are not independent sample sizes.

## Methods

- **Raw:** pass the numerical context to Chronos.
- **Linear:** fill missing entries with linear interpolation (endpoint carry).
- **Impute:** sample four correlated latent histories by Kalman forward filtering and backward sampling under a Gaussian local-level working model; restore all available measurements exactly.
- **Smooth:** sample four full latent trajectories, including at measured timestamps.
  
Both latent-history variants estimate seasonal offsets and fixed equal process/measurement variances using robust historical statistics. The model is a plug-in approximation, not an identified clean-data posterior. Forecast paths are decoded to the original units before pooling; no checkpoint is fine-tuned.

## Results

High diffuse measurement noise increases main raw CRPS by 88.2% relative to no injection. Across all contaminated main cases, the imputation CRPS ratio is 1.001, the linear ratio 1.028, and the smoothing ratio 1.099 (lower is better). In the smaller high-severity comparison, imputation reduces CRPS by 2.7%, 12.6%, 15.3%, and 5.3% for public, real-derived, mixed, and synthetic-only checkpoints. Relative robustness does not imply good absolute forecasting accuracy. Reference 80% empirical intervals remain undercovered in aggregate.

![Main results](figures/main_methods.png)

![Imputation across mechanisms](figures/ablation_heatmap.png)

## Review without GPU

Use a Python 3.10+ environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python analysis/derive_results.py
(cd capstone && python -m unittest -v)
```

Tables and plots are regenerated under `analysis/generated/`. Recomputed output is in `tables/` and `figures/`. Each `results/*/manifest.json` records the actual run parameters. Run `python analysis/validate_runs.py` to check record completeness and paired case keys. `cases.jsonl` records per-case metrics, timings, and summary scales. Aggregate ratios weight datasets and mechanism–severity groups equally via a geometric mean. WQL ratios use paired targets; coverage is averaged arithmetically. Bootstrap intervals are descriptive, conditioned on the selected series.

## Reproduce inference

Install a compatible PyTorch version first (BF16-capable CUDA recommended), then `python -m pip install -r requirements-inference.txt`. The inference runs used Python 3.10, PyTorch 2.5.1+cu124, and an RTX 4060 Laptop GPU; exact GPU numerical reproducibility is not guaranteed. Public model weights and datasets require internet/cache. For the local models, place the separately recovered course weights under `runs/{real,mixed,synthetic}/model/` at the specified root. Do not overwrite the original evaluation records. The summed per-row timings are 30.6 minutes (main) and 13.7 minutes (checkpoint comparison), excluding model and data loading.

```bash
python -u capstone/run_capstone.py --root . --out rerun/main_public \
  --models public --limit 8 --methods raw linear impute smooth \
  --samples 40 --contexts 4 --batch 2 --repeats 2 --device cuda
python -u capstone/run_capstone.py --root . --out rerun/ablation \
  --models public real mixed synthetic --limit 4 --pilot \
  --methods raw impute smooth --samples 40 --contexts 4 --batch 2 --device cuda
python capstone/summarize.py rerun/main_public
python capstone/summarize.py rerun/ablation
```

A surrogate smoke test, not scientific evidence, is available via `--toy --limit 2 --pilot`. Raw historical observations, weights and private saved paths are not redistributed.

## Diagnostic recreation

The recorded token audit contains 400 saved forecast files and 1,150 history draws, with empirical CRPS checked against each case row. The saved files cover illustrative first-selected high-severity cases, not all inputs. To recreate the diagnostics, use the saved forecast NPZ files from these runs (or regenerate with the settings above), matching the recorded case hashes; copy only matching names into `results/{main_public,ablation}/examples/` (100 and 300 files respectively). Then run:

```bash
python analysis/audit_saved.py
python analysis/plot_cases.py
```

The hash is the first 12 hex characters of SHA256 of the Python string representation of the tuple (model, dataset, id, kind, severity, repeat, method), as in the runner. These scripts need private examples; the recorded aggregate analysis does not.

## Limitations

Small samples; one training seed; possible upstream benchmark exposure; exploratory design; fixed plug-in state-space parameters; no formally calibrated intervals; right-padding sensitivity for decoder-only checkpoints; different Monte Carlo batch shapes. The state-space approach does not detect finite outliers. The published figures are selected examples; no causal claim about pretraining composition is made.

## References

- Ansari et al. (2024), [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815).
- [Chronos-Forecasting v1.5.3](https://github.com/amazon-science/chronos-forecasting/tree/v1.5.3), [model configuration](https://huggingface.co/amazon/chronos-t5-mini/blob/main/config.json), [benchmark datasets](https://huggingface.co/datasets/autogluon/chronos_datasets).
- Ruckdeschel (2010), [Optimally (Distributional-)Robust Kalman Filtering](https://arxiv.org/abs/1004.3393).
- Carter and Kohn (1994), [On Gibbs Sampling for State Space Models](https://doi.org/10.1093/biomet/81.3.541), Section 2.2 and Appendix 1 (state-trajectory sampling).
- Kim et al. (2023), [Probabilistic Imputation for Time-series Classification with Missing Data](https://proceedings.mlr.press/v202/kim23m.html).
- Zhao et al. (2026), [TS-Fault](https://arxiv.org/abs/2606.18539).
- Alexandrov et al. (2020), [GluonTS](https://jmlr.org/papers/v21/19-820.html).
- Godahewa et al. (2021), [Monash Time Series Forecasting Archive](https://arxiv.org/abs/2105.06643).
- Hyndman and Koehler (2006), [Another Look at Measures of Forecast Accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001).
- Gneiting and Raftery (2007), [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437).
- Pant (2026), [Chronos style probabilistic forecasting: course-scale reproduction and training-data ablation](https://github.com/anjaneyapant/chronos-reproduction), Advanced Simulations final project, Rutgers University.

The implementation uses state-space sampling and standard numerical interpolation, not learned imputation or a reproduction of another paper's full algorithm. No third-party paper PDFs, model weights or raw benchmark data are included. A software license has not been selected.
