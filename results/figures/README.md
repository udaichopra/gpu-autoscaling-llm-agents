# Figures

All figures are saved at 150 dpi. Test period = hours 96-167 (3 days) x 5 GPU pools = 360 decisions per method.

## Results (made by `scripts/plot_results.py`)

| File | Caption |
|---|---|
| `fig_a_lead1_bars.png` | Hours with too few GPUs (left) and total GPU-hours used (right) for every method at lead 1, coloured by family (simple baselines, forecast-based without an LLM, LLM agents). |
| `fig_b_tradeoff.png` | Cost-vs-safety trade-off at lead 1: total GPU-hours (x) against hours with too few GPUs (y), one labelled point per method; bottom-left is best. |
| `fig_c_cost_vs_lead.png` | Cost (5 x short GPU-hours + idle GPU-hours) at lead times 1, 2 and 3 hours for reactive, buffer, point_forecast, fixed_margin, conformal_upper, conformal_reactive and llm_agent_learning. |
| `fig_d_cost_per_day.png` | RQ3: left, cost on each test day at lead 1 for llm_agent (no learning) and llm_agent_learning, with conformal_upper (no LLM) as a grey reference bar; right, cumulative cost of both agents over the 72 test hours (all 5 pools added up), with dotted lines between the days. |

## Earlier figures (made by the original data and baseline scripts)

| File | Caption |
|---|---|
| `baselines.png` | Hours with too few GPUs and total GPU-hours for the five original baselines, as in the submitted report (buffer not yet capped at the pool max). |
| `pool_6eeb548f_31598c9e.png` | One week of normalized traffic, GPUs used by Alibaba and average token sizes for pool 6eeb548f_31598c9e (daily cycle). |
| `pool_6eeb548f_a4c9b5cf.png` | Same for pool 6eeb548f_a4c9b5cf (daily cycle). |
| `pool_986b967e_4d23f9cb.png` | Same for pool 986b967e_4d23f9cb (switches on and off). |
| `pool_986b967e_645891f5.png` | Same for pool 986b967e_645891f5 (switches on and off). |
| `pool_986b967e_a4c9b5cf.png` | Same for pool 986b967e_a4c9b5cf (switches on and off). |
