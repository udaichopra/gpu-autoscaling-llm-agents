#!/usr/bin/env bash
# Reruns every step of the project, in order, from data/processed/pools_needed.csv.
#
#   bash scripts/run_all.sh             everything, including the LLM agent runs (about 55 minutes; 52 measured on an M4 Pro)
#   bash scripts/run_all.sh --skip-llm  reuse the saved agent logs (about 10 seconds)
#
# The data preparation (download_data.sh, build_pools.py, capacity_model.py) and the
# original baselines (baselines.py, zero_traffic_gpus.py, plot_baselines.py) are NOT rerun
# here, so the numbers already in the submitted reports are never overwritten.
# Run from the project root with the .venv set up (see README "How to reproduce").

set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

SKIP_LLM=0
if [[ "${1:-}" == "--skip-llm" ]]; then
    SKIP_LLM=1
fi

if [[ ! -f data/processed/pools_needed.csv ]]; then
    echo "data/processed/pools_needed.csv is missing: run download_data.sh, build_pools.py and capacity_model.py first"
    exit 1
fi

# Seconds per step, for the summary
TIMES=results/run_times.csv
echo "step,seconds" > "$TIMES"

step() {
    local name=$1
    shift
    echo
    echo "=== $name"
    local start=$(date +%s)
    "$@"
    echo "$name,$(( $(date +%s) - start ))" >> "$TIMES"
}

step "1 check_scoring"        python scripts/check_scoring.py
step "2 sensitivity"          python scripts/sensitivity.py
step "3a forecast_lstm"       python scripts/forecast_lstm.py
step "3b forecast_lag"        python scripts/forecast_lag.py
step "3c choose_forecaster"   python scripts/choose_forecaster.py
step "4 uncertainty"          python scripts/uncertainty.py
step "5 build_results"        python scripts/build_results.py
step "sanity_checks"          python scripts/sanity_checks.py

if [[ $SKIP_LLM -eq 0 ]]; then
    if ! curl -s http://127.0.0.1:11434/api/version > /dev/null; then
        echo "The Ollama server isn't running. Start it in another terminal with: ollama serve"
        exit 1
    fi
    echo
    echo "Estimated run time for the agent runs: about 55 minutes (52 measured on an Apple M4 Pro)"
    step "6 agent nolearn lead1"   python scripts/agent.py --mode nolearn --lead 1
    step "7 agent learning lead1"  python scripts/agent.py --mode learning --lead 1
    step "8 agent learning lead2"  python scripts/agent.py --mode learning --lead 2
    step "8 agent learning lead3"  python scripts/agent.py --mode learning --lead 3
    step "9 agent repeat run"      python scripts/agent.py --mode nolearn --lead 1 \
        --pools 6eeb548f_31598c9e 986b967e_4d23f9cb --hours 24 --log results/agent_log_repeat.csv
else
    echo
    echo "=== skipping the LLM runs, reusing the saved logs in results/"
    for f in results/agent_log_nolearn.csv results/agent_log_learning.csv results/agent_log_learning_lead2.csv \
             results/agent_log_learning_lead3.csv results/agent_log_repeat.csv; do
        [[ -f "$f" ]] || { echo "missing $f - run without --skip-llm first"; exit 1; }
    done
fi

step "6-8 score agents"        python scripts/build_results.py
step "9 verify_agents"         python scripts/verify_agents.py
step "RQ3 evaluation"          python scripts/rq3_evaluation.py
step "cost-weight sensitivity" python scripts/cost_weight_sensitivity.py
step "10 plot_results"         python scripts/plot_results.py
step "10 write_summary"        python scripts/write_summary.py

echo
echo "Done. Results are in results/, figures in results/figures/, summary in results/summary.txt"
