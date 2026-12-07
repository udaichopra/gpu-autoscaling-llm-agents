# Bar charts comparing the baselines on shortfall and cost.

import matplotlib.pyplot as plt
import pandas as pd

results = pd.read_csv("results/baselines.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# Left: how often each method had too few GPUs (lower is safer)
ax1.bar(results["method"], results["shortfall_hours"])
ax1.set_title("Hours with too few GPUs")
ax1.set_ylabel("Hours (out of 360)")

# Right: how many GPUs each method used in total (lower is cheaper)
ax2.bar(results["method"], results["total_gpu_hours"])
ax2.set_title("Total GPU-hours used")
ax2.set_ylabel("GPU-hours")

plt.tight_layout()
plt.savefig("results/figures/baselines.png", dpi=150)
print("Saved results/figures/baselines.png")