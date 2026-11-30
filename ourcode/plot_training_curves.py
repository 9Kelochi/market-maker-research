"""Learning curves for the MAPPO runs.
    uv run python ourcode/plot_training_curves.py results/mappo_team_log.csv results/mappo_indiv_log.csv
-  team P&L per episode + 5-episode rolling mean, -  share of WITHDRAW_BOTH per episode
(a uniform random policy would sit at 1/6), -  PPO loss.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import config as C

paths = [Path(a) for a in sys.argv[1:]] or [C.RESULTS_DIR / "mappo_team_log.csv", C.RESULTS_DIR / "mappo_indiv_log.csv"]
colors = {"team": "#1f77b4", "individual": "#d62728"}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), dpi=200)
for p in paths:
    d = pd.read_csv(p)
    mode = d.reward_mode.iloc[0] if "reward_mode" in d else p.stem
    c = colors.get(mode, "gray")
    ax[0].plot(d.episode, d.team_pnl_dollars, color=c, alpha=.25, lw=1)
    ax[0].plot(d.episode, d.team_pnl_dollars.rolling(15, min_periods=1).median(), color=c, lw=2, label=f"{mode} reward")
    w = d.get("n_WITHDRAW_BOTH", pd.Series(0, index=d.index)).fillna(0) / d.decisions
    ax[1].plot(d.episode, w, color=c, lw=1.5, label=f"{mode} reward")
    ax[2].plot(d.episode, d.loss, color=c, lw=1.2, label=f"{mode} reward")
    ax[2].set_yscale("symlog", linthresh=1)
ax[0].axhline(0, color="k", lw=.8); ax[0].set_yscale("symlog", linthresh=100); ax[0].set_title("(a) Team P&L per episode\n(line = 15-episode median)", fontsize=9, fontweight="bold"); ax[0].set_ylabel("$ (symlog)")
ax[1].axhline(1 / 6, color="k", ls="--", lw=1); ax[1].text(1, 1 / 6 + .005, "uniform random = 1/6", fontsize=7)
ax[1].set_title("(b) Share of decisions that\nwithdraw both quotes", fontsize=9, fontweight="bold"); ax[1].set_ylim(0, 0.4)
ax[2].set_title("(c) PPO loss", fontsize=9, fontweight="bold")
for a in ax:
    a.set_xlabel("Training episode", fontsize=8); a.grid(ls=":", alpha=.5); a.tick_params(labelsize=7); a.legend(fontsize=7, frameon=False)
plt.tight_layout(); out = C.RESULTS_DIR / "mappo_training_curves.png"; plt.savefig(out, bbox_inches="tight"); print("saved", out)