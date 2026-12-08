"""
Final analysis (v2): paired shock-minus-no-shock effects for the four metrics in the project abstract, plus direct
comparisons between policy families .

    uv run python ourcode/final_analysis.py results/matched_passive results/matched_ippo results/matched_mappo_team results/matched_mappo_individual --max-seed 20

Metrics (each = shock run minus the matching no-shock run, same seed):
  P1 depth_drop     : min bid depth in first 2 min after shock / mean bid depth in the 5 min before - 1
  P2 spread_widen   : mean spread in first 5 min after shock minus pre-shock median spread (cents)
  P3 withdraw_share : share of agent decisions in first 10 min after shock that are WITHDRAW_BOTH (voluntary only)
  impact_bps        : lowest mid-price in first 2 min after shock vs mean mid before, in basis points
                      (PROXY for execution slippage: the shock order's own fill price is not logged)
  vol_bps           : std of 5-second mid-price log returns in first 5 min after shock, in basis points
  recovery_s        : seconds until spread <= baseline+2 cents AND bid depth >= 90% of pre-shock depth for 60 s
                      (capped at 1200 s if it never recovers)
  quote_corr        : mean pairwise correlation across the 3 agents of their open-order counts, per minute, 20 min after shock
Direct comparisons (family A minus family B, same seed and shock size) are printed for --contrast-frac.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

warnings.filterwarnings("ignore", category=RuntimeWarning)
T = C.SHOCK_SECONDS
CAP = 50
MAX_SEED = 0
MIN_FILL = 0.95
PRIMARY = ["depth_drop", "spread_widen", "withdraw_share"]
EXTRA = ["impact_bps", "vol_bps", "recovery_s", "quote_corr"]
ALLM = PRIMARY + EXTRA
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
    t = next((TC[k] for k in sorted(TC) if k >= n - 1), 1.96)
    return x.mean(), t * x.std(ddof=1) / np.sqrt(n), n


def recovery_time(obs, base_spread, pre_depth, hold=60, tol=2.0, depth_frac=0.9, horizon=1200):
    if not (pre_depth and pre_depth > 0) or np.isnan(base_spread):
        return np.nan
    post = obs[(obs.sim_time_s >= T) & (obs.sim_time_s < T + horizon)]
    ok = ((post.spread_cents <= base_spread + tol) & (post.bid_depth >= depth_frac * pre_depth)).to_numpy()
    t = post.sim_time_s.to_numpy()
    for i in range(len(t)):
        j = int(np.searchsorted(t, t[i] + hold))
        if j > len(t):
            break
        if ok[i:j].all():
            return float(t[i] - T)
    return float(horizon)


def quote_corr(g):
    p = g[g.who.str.startswith("PPO") & (g.sim_time_s >= T) & (g.sim_time_s < T + 1200)].copy()
    if p.empty:
        return np.nan
    p["bin"] = (p.sim_time_s // 60).astype(int)
    w = p.pivot_table(index="bin", columns="who", values="n_open_orders", aggfunc="first")
    if w.shape[1] < 2 or len(w) < 4:
        return np.nan
    c = w.corr().to_numpy()
    off = c[~np.eye(len(c), dtype=bool)]
    return float(np.nanmean(off)) if np.isfinite(off).any() else np.nan


def run_metrics(g):
    obs = g[g.who == "OBSERVER"].sort_values("sim_time_s")
    bid = pd.to_numeric(obs.best_bid, errors="coerce"); ask = pd.to_numeric(obs.best_ask, errors="coerce")
    obs = obs.assign(spread_cents=pd.to_numeric(obs.spread_cents, errors="coerce"), mid=(bid + ask) / 2)
    pre = obs[(obs.sim_time_s >= T - 300) & (obs.sim_time_s < T)]
    post2 = obs[(obs.sim_time_s >= T) & (obs.sim_time_s < T + 120)]
    post5 = obs[(obs.sim_time_s >= T) & (obs.sim_time_s < T + 300)]
    pre_depth = pre.bid_depth.mean()
    base_spread = pre.spread_cents.median()
    pre_mid = pre.mid.mean()
    p = g[g.who.str.startswith("PPO") & (g.sim_time_s >= T) & (g.sim_time_s < T + 600)]
    m5 = post5.mid.dropna()
    return {
        "pre_depth": pre_depth,
        "depth_drop": (post2.bid_depth.min() / pre_depth - 1) if pre_depth and pre_depth > 0 else np.nan,
        "spread_widen": post5.spread_cents.mean() - base_spread,
        "withdraw_share": (p.action == "WITHDRAW_BOTH").mean() if len(p) else np.nan,
        "at_cap_share": (p.inventory.abs() >= CAP).mean() if len(p) else np.nan,
        "impact_bps": (post2.mid.min() / pre_mid - 1) * 1e4 if pre_mid and pre_mid > 0 else np.nan,
        "vol_bps": np.log(m5[m5 > 0]).diff().std() * 1e4 if len(m5) > 3 else np.nan,
        "recovery_s": recovery_time(obs, base_spread, pre_depth),
        "quote_corr": quote_corr(g),
        "shock_filled": g.shock_filled.max() if "shock_filled" in g else np.nan,
        "shock_target": g.shock_target.max() if "shock_target" in g else np.nan,
    }


def load(folder):
    df = pd.read_csv(Path(folder) / "evaluation.csv")
    keep = "ppo" if (df.policy == "ppo").any() else df.policy.iloc[0]
    df = df[df.policy == keep].copy()
    if MAX_SEED:
        df = df[df.seed <= MAX_SEED].copy()
    if "shock_frac" not in df:
        df["shock_frac"] = np.where(df.shock == 1, -1.0, 0.0)
    return df


def paired(df):
    rows = [{"seed": seed, "frac": frac, **run_metrics(g)} for (seed, frac), g in df.groupby(["seed", "shock_frac"])]
    r = pd.DataFrame(rows)
    base = r[r.frac == 0].set_index("seed")
    out = []
    for frac in sorted(f for f in r.frac.unique() if f != 0):
        on = r[r.frac == frac].set_index("seed")
        d = pd.DataFrame({m: on[m] - base[m] for m in ALLM + ["at_cap_share"]})
        d["shock_filled"], d["shock_target"], d["pre_depth"] = on.shock_filled, on.shock_target, on.pre_depth
        d["dose"] = on.shock_filled / on.pre_depth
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
    w = p.pivot_table(index=["seed", "shock_frac", "bin"], columns="who", values="action", aggfunc="first").dropna()
    if w.empty:
        return {}
    a = w.to_numpy()
    same = (a == a[:, [0]]).all(axis=1); wd = (a == "WITHDRAW_BOTH").all(axis=1)
    cats = np.unique(a)
    pr = np.array([[np.mean(a[:, i] == c) for c in cats] for i in range(a.shape[1])])
    return {"all_same": same.mean(), "chance_same": float(np.sum(np.prod(pr, axis=0))), "all_withdraw": wd.mean(), "n": len(w)}


def pick_frac(fracs, want):
    pos = [f for f in fracs if f > 0]
    return min(pos, key=lambda f: abs(f - want)) if pos else (-1.0 if -1.0 in fracs else None)


def find(store, key):
    return next((n for n in store if key in n), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--frac", type=float, default=0.5, help="shock fraction shown in the forest plot")
    ap.add_argument("--contrast-frac", type=float, default=0.75, help="shock fraction for the family-vs-family contrasts")
    ap.add_argument("--min-fill", type=float, default=0.95)
    ap.add_argument("--max-seed", type=int, default=0)
    args = ap.parse_args()
    global MIN_FILL, MAX_SEED
    MIN_FILL, MAX_SEED = args.min_fill, args.max_seed

    summary, store = [], {}
    for f in args.folders:
        name = Path(f).name
        df = load(f)
        d = paired(df)
        store[name] = d
        print("\n" + "=" * 90 + f"\n{name}   ({df.seed.nunique()} seeds)\n" + "=" * 90)
        for frac, g in d.groupby("frac"):
            label = "full sweep (as run)" if frac == -1 else f"shock = {frac:.2f} x pre-shock bid depth"
            print(f"  {label}   median fill {g.shock_filled.median():.0f} shares, n={len(g)} seeds")
            for m in ALLM + ["at_cap_share"]:
                mu, h, n = ci(g[m]); pos = int((g[m] > 0).sum())
                print(f"    {m:15s} {mu:9.3f} +/- {h:7.3f}   (positive in {pos}/{n})")
                summary.append({"family": name, "frac": frac, "metric": m, "mean": mu, "ci95": h, "n": n, "n_positive": pos})
        s = synchrony(df)
        if s:
            print(f"  Action synchrony: all-3-same {s['all_same']:.3f} vs chance {s['chance_same']:.3f} "
                  f"(excess {s['all_same'] - s['chance_same']:+.3f}); all-3 WITHDRAW {s['all_withdraw']:.3f}  (n={s['n']} agent-minutes)")
            summary.append({"family": name, "frac": np.nan, "metric": "sync_excess", "mean": s["all_same"] - s["chance_same"],
                            "ci95": np.nan, "n": s["n"], "n_positive": np.nan})

    # direct comparisons between families (same seed, same shock size) ----
    pairs = [("team", "ippo", "coordinated MAPPO minus independent PPO   <-- the research question"),
             ("team", "individual", "team-reward MAPPO minus individual-reward MAPPO   <-- the control group"),
             ("individual", "ippo", "individual-reward MAPPO minus independent PPO"),
             ("ippo", "passive", "independent PPO minus passive"),
             ("team", "passive", "team MAPPO minus passive"),
             ("individual", "passive", "individual MAPPO minus passive")]
    print("\n" + "=" * 90 + f"\nFAMILY-VS-FAMILY DIFFERENCES IN SHOCK EFFECT  (shock size {args.contrast_frac}x depth; mean +/- 95% CI)\n" + "=" * 90)
    for a_key, b_key, title in pairs:
        an, bn = find(store, a_key), find(store, b_key)
        if not an or not bn or an == bn or not len(store[an]) or not len(store[bn]):
            continue
        for frac in sorted(store[an].frac.unique()):
            A = store[an][store[an].frac == frac].set_index("seed"); B = store[bn][store[bn].frac == frac].set_index("seed")
            common = A.index.intersection(B.index)
            if len(common) < 2:
                continue
            show = abs(frac - args.contrast_frac) < 1e-9 or frac == -1
            if show:
                print(f"\n  {title}   (size {frac}, n={len(common)})")
            for m in ALLM:
                mu, h, n = ci(A.loc[common, m] - B.loc[common, m])
                summary.append({"family": f"{an}_minus_{bn}", "frac": frac, "metric": m, "mean": mu, "ci95": h, "n": n,
                                "n_positive": int(((A.loc[common, m] - B.loc[common, m]) > 0).sum())})
                if show:
                    flag = "" if (np.isnan(h) or abs(mu) <= h) else "   <-- excludes zero"
                    print(f"    {m:15s} {mu:9.3f} +/- {h:7.3f}{flag}")
    pd.DataFrame(summary).to_csv(C.RESULTS_DIR / "final_summary.csv", index=False)

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(store)
    cols = ["#6b6b6b", "#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.0), dpi=200)
    rng = np.random.RandomState(0)
    for a, m in zip(ax[:3], PRIMARY):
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
    for i, nme in enumerate(names):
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
