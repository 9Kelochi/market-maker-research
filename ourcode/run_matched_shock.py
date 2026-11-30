"""
Depth-matched shocks for any policy family, with a dose-response.

The issue is that a fixed-size market sell shock can produce very different actual fills because it only executes against whatever bid liquidity is available at 
that moment. To make results comparable across runs, the shock is instead defined as a fraction of the visible bid depth immediately 
before the shock, using depth measured from the corresponding no-shock run.

    uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family ippo --seeds 1 2 3 --fractions 0.25 0.5 1.0
    uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family mappo_team --checkpoint models/cooperative_mappo/team.pt ...
    uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family mappo_individual --checkpoint models/cooperative_mappo/individual.pt ...
    uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family passive ...

Output: results/matched_<family>/evaluation.csv  (extra columns: shock_frac, shock_target; no-shock rows have shock_frac=0).
Analyse with: uv run python ourcode/final_analysis.py results/matched_ippo results/matched_mappo_team ...
Cost per seed: 1 no-shock run + 1 run per fraction.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate_agents as evaluation

T = C.SHOCK_SECONDS


def matched_size(off_rows, frac, minimum=10, fallback=500):
    """Shock size = frac * mean visible bid depth in the 60 s before the shock (from the no-shock run)."""
    d = [r["bid_depth"] for r in off_rows
         if r["who"] == "OBSERVER" and T - 60 <= r["sim_time_s"] < T and r["bid_depth"] == r["bid_depth"]]
    depth = float(np.mean(d)) if d else float(fallback)
    return max(minimum, int(round(frac * depth))), depth


def load_models(family, checkpoint, sample):
    if family == "passive":
        return [None] * C.N_PPO, False
    if family == "ippo":
        from stable_baselines3 import PPO
        folder = C.ROOT / "models" / "shared_ippo"
        return [PPO.load(str(folder / f"ppo_agent_{i + 1}.zip"), device="cpu") for i in range(C.N_PPO)], True
    import evaluate_mappo as em
    actor = em.load_actor(checkpoint)
    pol = em.MappoPolicy(actor, deterministic=not sample)
    return [pol] * C.N_PPO, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["ippo", "mappo_team", "mappo_individual", "passive"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    ap.add_argument("--sample", action="store_true", help="MAPPO: sample actions (recommended; matches training)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    models, use_ppo = load_models(args.family, args.checkpoint, args.sample)
    out = C.RESULTS_DIR / f"matched_{args.tag or args.family}"
    out.mkdir(parents=True, exist_ok=True)
    reseed = None
    if args.family.startswith("mappo"):
        import torch
        reseed = lambda s: torch.manual_seed(10_000 + s)   # same sampled actions in paired runs until the shock

    rows = []
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        if reseed: reseed(seed)
        off = evaluation.run_one(models=models, use_ppo=use_ppo, shock_on=False, seed=seed)
        for r in off:
            r["shock_frac"], r["shock_target"] = 0.0, 0
        rows += off
        for frac in args.fractions:
            size, depth = matched_size(off, frac)
            C.SHOCK_SIZE = size
            print(f"  fraction {frac}: pre-shock bid depth {depth:.0f} -> shock size {size}", flush=True)
            if reseed: reseed(seed)
            on = evaluation.run_one(models=models, use_ppo=use_ppo, shock_on=True, seed=seed)
            for r in on:
                r["shock_frac"], r["shock_target"] = frac, size
            filled = max((r.get("shock_filled", 0) for r in on), default=0)
            print(f"    filled {filled}/{size}", flush=True)
            rows += on
        pd.DataFrame(rows).to_csv(out / "evaluation.csv", index=False)   # save after every seed
    print(f"\nSaved {out / 'evaluation.csv'}")


if __name__ == "__main__":
    main()