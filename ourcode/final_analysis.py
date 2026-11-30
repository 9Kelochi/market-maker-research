"""
Final analysis: the pre-specified primary metrics, paired by seed, for any number of result folders.

    uv run python ourcode/final_analysis.py results/matched_ippo results/matched_mappo_team results/matched_mappo_individual
    uv run python ourcode/final_analysis.py results/shared_ippo_shock_20000        # older fixed-size runs also work
    options: --frac 0.5   (which shock fraction to show in the forest plot)

PRIMARY METRICS (shock run minus the matching no-shock run, same seed):
  P1 depth_drop     : (minimum bid depth in the first 2 min after the shock) / (mean bid depth in the 5 min before) - 1
  P2 spread_widen   : mean spread in the first 5 min after the shock minus the pre-shock median spread (cents)
  P3 withdraw_share : share of agent decisions in the first 10 min after the shock that choose WITHDRAW_BOTH
                      (voluntary only; agents blocked by the +/-50 inventory cap are NOT counted as withdrawn)
SECONDARY: at_cap_share (decisions made while at the inventory cap), action synchrony vs chance.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

T = C.SHOCK_SECONDS
CAP = 50
MIN_FILL = 0.95   # set by --min-fill: shocked runs filled below this share of their target are dropped (0 = keep all)
METRICS = ["depth_drop", "spread_widen", "withdraw_share"]
LABELS = {"depth_drop": "P1  bid-depth drop\n(fraction of pre-shock depth)",
          "spread_widen": "P2  spread widening\n(cents)",
          "withdraw_share": "P3  voluntary withdrawal\n(share of decisions)"}
TC = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20,
      12: 2.18, 13: 2.16, 14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09, 25: 2.06, 30: 2.04}


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return (x.mean() if n else np.nan), np.nan, n
    df = n - 1
    t = next((TC[k] for k in sorted(TC) if k >= df), 1.96)
    return x.mean(), t * x.std(ddof=1) / np.sqrt(n), n


def run_metrics(g):
    obs = g[g.who == "OBSERVER"]
    spread = pd.to_numeric(obs.spread_cents, errors="coerce")
    obs = obs.assign(spread_cents=spread)
    pre = obs[(obs.sim_time_s >= T - 300) & (obs.sim_time_s < T)]
    post2 = obs[(obs.sim_time_s >= T) & (obs.sim_time_s < T + 120)]
    post5 = obs[(obs.sim_time_s >= T) & (obs.sim_time_s < T + 300)]
    pre_depth = pre.bid_depth.mean()
    p = g[g.who.str.startswith("PPO") & (g.sim_time_s >= T) & (g.sim_time_s < T + 600)]
    return {
        "pre_depth": pre_depth,
        "depth_drop": (post2.bid_depth.min() / pre_depth - 1) if pre_depth and pre_depth > 0 else np.nan,
        "spread_widen": post5.spread_cents.mean() - pre.spread_cents.median(),
        "withdraw_share": (p.action == "WITHDRAW_BOTH").mean() if len(p) else np.nan,
        "at_cap_share": (p.inventory.abs() >= CAP).mean() if len(p) else np.nan,
        "shock_filled": g.shock_filled.max() if "shock_filled" in g else np.nan,
        "shock_target": g.shock_target.max() if "shock_target" in g else np.nan,
    }


def load(folder):
    df = pd.read_csv(Path(folder) / "evaluation.csv")
    keep = "ppo" if (df.policy == "ppo").any() else df.policy.iloc[0]   # passive-only folders keep "passive"
    df = df[df.policy == keep].copy()
    if "shock_frac" not in df:                       # older fixed-size runs: label the shock "full"
        df["shock_frac"] = np.where(df.shock == 1, -1.0, 0.0)
    return df


def paired(df):
    rows = []
    for (seed, frac), g in df.groupby(["seed", "shock_frac"]):
        rows.append({"seed": seed, "frac": frac, **run_metrics(g)})
    r = pd.DataFrame(rows)
    base = r[r.frac == 0].set_index("seed")
    out = []
    for frac in sorted(f for f in r.frac.unique() if f != 0):
        on = r[r.frac == frac].set_index("seed")
        d = pd.DataFrame({m: on[m] - base[m] for m in METRICS + ["at_cap_share"]})
        d["shock_filled"] = on.shock_filled
        d["shock_target"] = on.shock_target
        d["pre_depth"] = on.pre_depth
        d["dose"] = on.shock_filled / on.pre_depth            # ACTUAL shares sold / visible bid depth before the shock
        d["frac"] = frac
        if MIN_FILL and on.shock_target.notna().all():
            keep = (on.shock_filled >= MIN_FILL * on.shock_target).reindex(d.index).fillna(False)
            if (~keep).any():
                print(f"  (dropping {int((~keep).sum())} partially filled run(s) at fraction {frac}: seeds {list(d.index[~keep])})")
            d = d[keep]
        out.append(d.reset_index())
    return pd.concat(out) if out else pd.DataFrame()


def synchrony(df, bin_s=60):
    p = df[df.who.str.startswith("PPO")].copy()
    p["bin"] = (p.sim_time_s // bin_s).astype(int)
    keys = ["seed", "shock_frac", "bin"]
    w = p.pivot_table(index=keys, columns="who", values="action", aggfunc="first").dropna()
    if w.empty:
        return {}
    a = w.to_numpy()
    same = (a == a[:, [0]]).all(axis=1)
    wd = (a == "WITHDRAW_BOTH").all(axis=1)
    cats = np.unique(a)
    pr = np.array([[np.mean(a[:, i] == c) for c in cats] for i in range(a.shape[1])])
    return {"all_same": same.mean(), "chance_same": float(np.sum(np.prod(pr, axis=0))),
            "all_withdraw": wd.mean(), "n": len(w)}


def pick_frac(fracs, want):
    pos = [f for f in fracs if f > 0]
    if pos:
        return min(pos, key=lambda f: abs(f - want))
    return -1.0 if -1.0 in fracs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--min-fill", type=float, default=0.95,
                    help="drop shocked runs whose fill is below this share of the target (0 keeps everything)")
    args = ap.parse_args()
    global MIN_FILL
    MIN_FILL = args.min_fill

    summary, store = [], {}
    for f in args.folders:
        name = Path(f).name
        df = load(f)
        d = paired(df)
        store[name] = d
        print("\n" + "=" * 86 + f"\n{name}   ({df.seed.nunique()} seeds)\n" + "=" * 86)
        for frac, g in d.groupby("frac"):
            label = "full sweep (as run)" if frac == -1 else f"shock = {frac:.2f} x pre-shock bid depth"
            print(f"  {label}   median fill {g.shock_filled.median():.0f} shares, n={len(g)} seeds")
            for m in METRICS + ["at_cap_share"]:
                mu, h, n = ci(g[m])
                pos = int((g[m] > 0).sum())
                print(f"    {m:15s} {mu:9.3f} +/- {h:7.3f}   (positive in {pos}/{n})")
                summary.append({"family": name, "frac": frac, "metric": m, "mean": mu, "ci95": h, "n": n, "n_positive": pos})
        s = synchrony(df)
        if s:
            print(f"  Action synchrony: all-3-same {s['all_same']:.3f} vs chance {s['chance_same']:.3f} "
                  f"(excess {s['all_same'] - s['chance_same']:+.3f}); all-3 WITHDRAW {s['all_withdraw']:.3f}  (n={s['n']} agent-minutes)")
            summary.append({"family": name, "frac": np.nan, "metric": "sync_excess", "mean": s["all_same"] - s["chance_same"],
                            "ci95": np.nan, "n": s["n"], "n_positive": np.nan})
    pd.DataFrame(summary).to_csv(C.RESULTS_DIR / "final_summary.csv", index=False)

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(store)
    cols = ["#6b6b6b", "#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.0), dpi=200)
    rng = np.random.RandomState(0)
    for a, m in zip(ax[:3], METRICS):
        for i, nme in enumerate(names):
            d = store[nme]
            fr = pick_frac(sorted(d.frac.unique()), args.frac) if len(d) else None
            if fr is None:
                continue
            x = d[d.frac == fr][m].dropna().to_numpy()
            a.scatter(x, np.full(len(x), i) + rng.uniform(-.12, .12, len(x)), s=8, color=cols[i % 5], alpha=.4)
            mu, h, _ = ci(x)
            a.errorbar(mu, i, xerr=h, fmt="D", color=cols[i % 5], capsize=3, lw=1.6, ms=5)
        a.axvline(0, color="k", lw=.8); a.set_title(LABELS[m], fontsize=8, fontweight="bold")
        a.set_yticks(range(len(names))); a.set_ylim(len(names) - .4, -.6)
        a.set_yticklabels(names if a is ax[0] else [], fontsize=7); a.tick_params(labelsize=7); a.grid(axis="x", ls=":", alpha=.5)
    for i, nme in enumerate(names):                    # dose-response on the ACTUAL dose (filled / pre-shock depth)
        d = store[nme].dropna(subset=["dose", "depth_drop"])
        if len(d) < 2:
            continue
        ax[3].scatter(d.dose, d.depth_drop, s=7, color=cols[i % 5], alpha=.35)
        if len(d) >= 4 and d.dose.nunique() > 2:
            b = np.polyfit(d.dose, d.depth_drop, 1); xs = np.linspace(d.dose.min(), d.dose.max(), 20)
            ax[3].plot(xs, b[0] * xs + b[1], color=cols[i % 5], lw=1.4, label=f"{nme} (slope {b[0]:+.2f})")
    ax[3].axhline(0, color="k", lw=.8); ax[3].set_title("Dose-response of P1\n(x = shares sold / pre-shock depth)", fontsize=8, fontweight="bold")
    ax[3].tick_params(labelsize=7); ax[3].grid(ls=":", alpha=.5)
    if ax[3].get_legend_handles_labels()[0]:
        ax[3].legend(fontsize=5.5, frameon=False)
    plt.tight_layout(); out = C.RESULTS_DIR / "final_comparison.png"; plt.savefig(out, bbox_inches="tight")
    print(f"\nsaved {out} and {C.RESULTS_DIR / 'final_summary.csv'}")


if __name__ == "__main__":
    main()