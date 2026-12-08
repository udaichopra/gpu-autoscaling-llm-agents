# Uncertainty-Aware Auto-Scaling for GPU Servers Using LLM Decision Agents

CP493 Directed Research Project, Wilfrid Laurier University, Fall 2026
Student: Udai Chopra | Supervisor: Dr. Mustafa Daraghmeh

- Repository: https://github.com/udaichopra/gpu-autoscaling-llm-agents
- Project board: https://github.com/users/udaichopra/projects/2
- Paper: `paper/main.tex`

## Overview

AI services such as LLM chatbots run on expensive GPU servers, and demand for them changes constantly.
Running too few servers causes slow responses, while running too many wastes money on idle GPUs.

Existing auto-scalers either react after servers are already busy, trust a single demand forecast,
or add a fixed safety margin that does not adapt. This project explores whether an LLM decision agent
can choose the safety margin adaptively and learn from its own decisions.

## How the Framework Works

For each pool, each test hour (hours 96-167, the last three days of the week) and each lead time h, the framework runs one loop. A decision for hour t may only use data up to hour t - h.

1. **Predict:** a small neural network (`lag_mlp`, one model per lead time, shared by the five pools) forecasts GPU demand h hours ahead. It is trained once on targets up to hour 59, with early stopping on validation targets 60-71, and is never retrained.
2. **Range:** conformal prediction turns the forecast into an uncertainty range. The fixed range uses the 90th percentile of absolute errors on calibration targets 72 through 96 - h, inclusive, for lead h (72-95 at lead 1), so only errors already known at the first test decision are used. The adaptive range (adaptive conformal inference) widens or narrows as test errors become known.
3. **Decide:** the LLM agent (`llama3.1:8b`, run locally with Ollama) sees the pool's traffic pattern, the hour of day and lead time, the forecast and range in GPUs, the GPUs needed in the last 3 known hours, its previous decision and the pool's limits, and replies with a GPU count directly.
4. **Check:** the reply is parsed and the GPU count is clipped to the pool limits (1 to the pool max). If the reply is still invalid after 2 retries, the upper end of the adaptive range is used instead.
5. **Observe and score:** a simulator replays the real hour from the trace. Cost = 5 x shortfall GPU-hours + 1 x idle GPU-hours.
6. **Learn (learning agent only):** the agent is shown its last 5 outcomes in the pool and up to 3 short lessons it wrote after earlier mistakes, and it sees the adaptive range instead of the fixed one. "Recalibration" means only this adaptive conformal range; the forecaster itself is not retrained.

## Research Questions

- **RQ1:** Does an LLM decision agent that adapts the safety margin give a better trade-off between SLA violations and GPU cost than fixed-margin and single-forecast auto-scaling?
- **RQ2:** How does decision lead time (1, 2 or 3 hours ahead) affect the performance of each approach?
- **RQ3:** Does learning from outcomes (memory, reflection and forecaster recalibration) improve the agent's decisions over time compared with the same agent without learning?

## Methods Compared

Names as they appear in `results/final_results.csv`. "Last known hour" means h hours before the target hour.

| Method | Rule | Leads |
|---|---|---|
| `reactive` | GPUs needed in the last known hour | 1-3 |
| `yesterday` | GPUs needed at the same hour the day before | 1 |
| `buffer` | last known hour's GPUs needed x 1.2, rounded up and capped at the pool max | 1-3 |
| `alibaba` | the GPU count Alibaba actually ran (from the trace) | 1 |
| `hindsight` | the GPUs actually needed (perfect knowledge; a reference, not a real method) | 1 |
| `point_forecast` | the `lag_mlp` forecast, in GPUs | 1-3 |
| `fixed_margin` | upper end of the fixed range | 1-3 |
| `conformal_upper` | upper end of the adaptive range | 1-3 |
| `conformal_reactive` | the larger of `conformal_upper` and `reactive` | 1-3 |
| `llm_agent` | LLM agent without learning (same agent with memory, reflection and adaptive recalibration turned off) | 1 |
| `llm_agent_learning` | the proposed LLM agent, with memory, reflection and the adaptive range | 1-3 |
| `fixed_margin_naive` | `fixed_margin` built on a seasonal naive forecast (same hour yesterday), as a robustness check | 1 |
| `conformal_upper_naive` | `conformal_upper` built on the seasonal naive forecast, as a robustness check | 1 |

Every method's GPU count is clipped to 1 to the pool max before scoring.

## Data

This project uses the Alibaba **cluster-trace-v2026-maas** dataset, specifically `app_metrics.csv`:
one week of hourly LLM serving data per application, including normalized request rate, input and
output token sizes, GPU count, and response latency.

- Source: https://github.com/alibaba/clusterdata
- The data is not stored in this repository.
- Please cite the original paper, "Model-as-a-Service in the Wild: Characterizing Production LLM Inference Clusters at Scale" (Zheng et al., ACM SIGOPS ATC 2026), when using this dataset.

## Status

The experiments for RQ1-RQ3 are complete. The LLM agent runs are saved in `results/`, and every results table, figure and `results/summary.txt` can be rebuilt from them with `bash scripts/run_all.sh --skip-llm` (no LLM needed). The final paper is in `paper/main.tex` (IEEE conference format; it uses the figures in `results/figures/`).

## Paper

- Source: `paper/main.tex`, written with the IEEE conference template (IEEEtran).
- Figures are stored in `results/figures/`. `main.tex` sets `\graphicspath{{./}{../results/figures/}}`, so it finds them from the repository and also in Overleaf when the figures are uploaded next to `main.tex`.
- To build, run `pdflatex main.tex` twice from the `paper/` folder (the second run resolves cross-references).

## Future Work

- Direct comparison with a reinforcement learning agent (approved by supervisor as future work).

## How to reproduce

Tested on macOS with an Apple M4 Pro (24 GB), Python 3.9.6. PyTorch runs on the CPU.

### 1. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` is a `pip freeze` of the project's `.venv` (PyTorch 2.8.0, the newest version pip offers for Python 3.9; ollama 0.6.5).

### 2. Data

The data isn't in the repository. These scripts download it and build `data/processed/pools_needed.csv`:

```bash
bash scripts/download_data.sh
python scripts/build_pools.py
python scripts/capacity_model.py
```

### 3. Local LLM (only needed for the agent runs)

```bash
brew install ollama
ollama serve
ollama pull llama3.1:8b
```

Keep `ollama serve` running in its own terminal. The runs used:

| | |
|---|---|
| Model | `llama3.1:8b` |
| Digest | `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e` |
| Ollama | 0.40.21 |
| Options | temperature 0, seed 42, num_predict 120, `format="json"` |

These are saved in `results/agent_config.json`. `scripts/agent.py` stops if the model digest ever changes, so results stay comparable.

### 4. Run everything

```bash
bash scripts/run_all.sh
```

This reruns every step below, including the LLM agent runs. To reuse the saved agent logs instead (no Ollama needed):

```bash
bash scripts/run_all.sh --skip-llm
```

`run_all.sh` starts from `pools_needed.csv` and never reruns the original baseline scripts, so the submitted numbers in `results/baselines.csv`, `results/baselines_by_pool.csv`, `results/zero_traffic.csv` and `results/figures/baselines.png` are never overwritten.

### Run order

| Step | Script | Main output | Time (M4 Pro) |
|---|---|---|---|
| 1 | `check_scoring.py` | PASS/FAIL against the submitted baseline table | ~1 s |
| 2 | `sensitivity.py` | `results/sensitivity.csv` | <1 s |
| 3a | `forecast_lstm.py` | LSTM forecasts, `results/lstm_training.csv` | ~3 s |
| 3b | `forecast_lag.py` | lag-model forecasts, `results/lag_training.csv` | ~2 s |
| 3c | `choose_forecaster.py` | `forecasts.csv` (chosen model), `results/forecast_mae.csv` | ~1 s |
| 4 | `uncertainty.py` | `ranges.csv`, `results/range_coverage.csv` (upper-bound and two-sided coverage, forecast bias) | <1 s |
| 5 | `build_results.py` | `results/final_results*.csv` | <1 s |
| - | `sanity_checks.py` | no-peeking and file checks (PASS/FAIL) | ~1 s |
| 6 | `agent.py --mode nolearn --lead 1` | `results/agent_log_nolearn.csv` | 5.6 min |
| 7 | `agent.py --mode learning --lead 1` | `results/agent_log_learning.csv` | 15.6 min |
| 8 | `agent.py --mode learning --lead 2` and `--lead 3` | `results/agent_log_learning_lead2.csv`, `_lead3.csv` | 15.2 min each |
| 9 | `agent.py` repeat run, then `verify_agents.py` | `results/agent_verification.csv`, `results/agent_repeatability.csv` | 0.8 min |
| RQ3 | `rq3_evaluation.py` (saved logs only, no LLM) | `results/rq3_evaluation.csv`, `results/rq3_hourly_costs.csv` | ~1 s |
| - | `cost_weight_sensitivity.py` (re-weights the saved results, no LLM) | `results/cost_weight_sensitivity.csv` | ~1 s |
| 10 | `plot_results.py`, `write_summary.py` | `results/figures/`, `results/summary.txt` | ~1 s |

Expected run time: about 10 seconds with `--skip-llm`, and about 55 minutes in total with the agent runs (52 minutes measured). Step times from the last run are in `results/run_times.csv`, and agent run times in `results/agent_run_times.csv`.

### Parameters

Every parameter lives in `configs/experiment.json`. That includes the time windows, lead times, LSTM and lag-model settings, training settings, the chosen forecaster, the conformal settings (alpha, gamma, margin percentile), the capacity factors, the shortfall weights for the cost-weight sensitivity, the metric definitions, the model name, temperature, seed, num_predict, the memory size, the reflection threshold and the RQ3 evaluation settings (agents compared, the "improve" rule and the significance test). The scripts read everything from there. The seed is 42 for `random`, `numpy`, `torch` and Ollama.

### Checking reproducibility

- `python scripts/check_scoring.py` prints `OVERALL: PASS`: the simulator reproduces the submitted baseline table exactly.
- `python scripts/sanity_checks.py` prints `OVERALL: PASS`: every lead-time check passes, the files have no NaN or negative values, and hindsight and alibaba behave as expected.
- After `bash scripts/run_all.sh --skip-llm`, `git status` should show no changed CSV or figure in `results/`. Only `results/run_times.csv` and `summary.txt` change, because they record run times.
- LLM repeatability: rerunning the no-learning agent on 48 decisions gave the same GPU count every time (`results/agent_repeatability.csv`).

The key numbers for each research question are in `results/summary.txt`, and the figures are described in `results/figures/README.md`.
