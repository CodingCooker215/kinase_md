import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd

#data in format of [location, name]
data = [
    {
        "name": "t232a_73",
        "file": "/Volumes/Jason/Simulations/RMSF/trajectory_t232a_73_self_RMSF.csv"
    },
    {
        "name": "t232a_94",
        "file": "/Volumes/Jason/Simulations/RMSF/trajectory_t232a_94_self_RMSF.csv"
    }
]


print(data[1]["name"])

RESIDUE_COL = "Residue"
RMSF_COL    = "RMSF_Angstrom"
 
# ── Plot ──────────────────────────────────────────────────────────────────────
 
n      = len(data)
colors = cm.tab10(np.linspace(0, 1, min(n, 10))) if n <= 10 \
         else cm.turbo(np.linspace(0, 1, n))
 
fig, ax = plt.subplots(figsize=(10, 4.5))
 
for entry, color in zip(data, colors):
    df = pd.read_csv(entry["file"])
    ax.plot(df[RESIDUE_COL]+76, df[RMSF_COL], linewidth=1.4,
            label=entry["name"], color=color)
 
ax.set_xlabel("Residue", fontsize=12)
ax.set_ylabel("RMSF (Å)", fontsize=12)
ax.set_title("Per-Residue RMSF", fontsize=14, fontweight="bold")
ax.legend(fontsize=10, framealpha=0.7)
ax.grid(True, linestyle="--", alpha=0.4)
plt.axvspan(142+76, 144+76, alpha=0.2, color="lime", label='DFG')
plt.axvspan(8+76, 13+76, alpha=0.2, color="red", label='G-loop')
plt.axvspan(43+76, 53+76, alpha=0.2, color="yellow", label="αC helix")
fig.tight_layout()
plt.show()