"""
Cost-weight sensitivity at lead 1.

The main cost counts one short GPU-hour as 5 idle GPU-hours. That 5 is a
choice, so this recomputes every method's cost with other shortfall weights
(idle weight stays 1) and shows how the ranking moves.

It also finds the break-even shortfall weight where each LLM agent costs the
same as fixed_margin, conformal_upper and buffer. Cost is a straight line in
the weight, so:
  agent has more shortfall but less idle  -> agent is cheaper below the break-even
  agent has less shortfall but more idle  -> agent is cheaper above the break-even
  one method is better (or equal) on both -> no break-even, it wins at every weight

Only re-weights the saved results (results/final_results.csv); no method is rerun.

Run from the project root (after build_results.py has scored the agents):
    python scripts/cost_weight_sensitivity.py

Output:
    results/cost_weight_sensitivity.csv   kind "cost": every method's cost and rank per weight
                                          kind "break_even": agent vs rival break-even weights
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import pandas as pd

from src.common import ROOT, load_config

AGENTS = ["llm_agent", "llm_agent_learning"]
RIVALS = ["fixed_margin", "conformal_upper", "buffer"]


def break_even(agent, rival, idle_weight):
    """Shortfall weight where the two costs are equal, and what it means."""
    more_short = agent["shortfall_gpu_hours"] - rival["shortfall_gpu_hours"]  # agent's extra short GPU-hours
    less_idle = rival["idle_gpu_hours"] - agent["idle_gpu_hours"]           # agent's idle GPU-hours saved
    if more_short > 0 and less_idle > 0:
        w = idle_weight * less_idle / more_short
        return w, f"agent cheaper while shortfall weight < {w:.1f}"
    if more_short < 0 and less_idle < 0:
        w = idle_weight * less_idle / more_short
        return w, f"agent cheaper while shortfall weight > {w:.1f}"
    if more_short >= 0 and less_idle <= 0 and (more_short, less_idle) != (0, 0):
        return None, "no break-even: rival has no more shortfall and no more idle GPU-hours, so it is cheaper at every weight"
    if more_short <= 0 and less_idle >= 0 and (more_short, less_idle) != (0, 0):
        return None, "no break-even: agent has no more shortfall and no more idle GPU-hours, so it is cheaper at every weight"
    return None, "no break-even: same shortfall and idle GPU-hours, equal cost at every weight"


def main():
    cfg = load_config()
    weights = cfg["sensitivity"]["shortfall_weights"]
    idle_weight = cfg["cost"]["idle_weight"]
    results = pd.read_csv(ROOT / "results/final_results.csv")
    lead1 = results[results["lead"] == 1].set_index("method")

    rows = []
    for w in weights:
        cost = w * lead1["shortfall_gpu_hours"] + idle_weight * lead1["idle_gpu_hours"]
        # hindsight is the perfect-knowledge reference, not a real method, so it isn't ranked
        rank = cost.drop("hindsight", errors="ignore").rank(method="min").astype(int)
        for method, c in cost.items():
            rows.append({"kind": "cost", "method": method, "shortfall_weight": w, "cost": int(c),
                         "rank": rank.get(method)})

    for agent in [a for a in AGENTS if a in lead1.index]:
        for rival in RIVALS:
            w, result = break_even(lead1.loc[agent], lead1.loc[rival], idle_weight)
            rows.append({"kind": "break_even", "method": agent, "rival": rival, "break_even_weight": w,
                         "result": result})

    columns = ["kind", "method", "rival", "shortfall_weight", "cost", "rank", "break_even_weight", "result"]
    table = pd.DataFrame(rows).reindex(columns=columns)
    for col in ["shortfall_weight", "cost", "rank"]:  # whole numbers, blank on break-even rows
        table[col] = table[col].astype("Int64")
    table.to_csv(ROOT / "results/cost_weight_sensitivity.csv", index=False)

    wide = table[table["kind"] == "cost"].pivot(index="method", columns="shortfall_weight", values="cost")
    print(f"Cost at lead 1 for shortfall weights {weights} (idle weight {idle_weight}):")
    print(wide.sort_values(cfg["cost"]["shortfall_weight"]).to_string())
    print("\nBreak-even shortfall weights:")
    for r in table[table["kind"] == "break_even"].itertuples(index=False):
        print(f"  {r.method} vs {r.rival}: {r.result}")
    print("\nSaved results/cost_weight_sensitivity.csv")


if __name__ == "__main__":
    main()
