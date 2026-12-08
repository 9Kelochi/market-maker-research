import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
M = ROOT / "models"

DATASET_FILES = {
    R / "matched_passive" / "evaluation.csv": "evaluations/passive.csv",
    R / "matched_ippo" / "evaluation.csv": "evaluations/independent_ppo.csv",
    R / "matched_mappo_team" / "evaluation.csv": "evaluations/mappo_team_reward.csv",
    R / "matched_mappo_individual" / "evaluation.csv": "evaluations/mappo_individual_reward.csv",
    R / "final_summary.csv": "final_summary.csv",
    R / "mappo_team_log.csv": "training_logs/mappo_team_log.csv",
    R / "mappo_indiv_log.csv": "training_logs/mappo_individual_log.csv",
}
MODEL_FILES = {
    M / "cooperative_mappo" / "team2.pt": "mappo_team_reward/team2.pt",
    M / "cooperative_mappo" / "individual2.pt": "mappo_individual_reward/individual2.pt",
    M / "shared_ippo" / "ppo_agent_1.zip": "independent_ppo/ppo_agent_1.zip",
    M / "shared_ippo" / "ppo_agent_2.zip": "independent_ppo/ppo_agent_2.zip",
    M / "shared_ippo" / "ppo_agent_3.zip": "independent_ppo/ppo_agent_3.zip",
}

DATASET_CARD = """---
tags:
- reinforcement-learning
- market-making
- limit-order-book
- abides
---
# ABIDES-NG market-maker shock experiments

Simulation output (no real market data) from a study of whether learning market makers withdraw liquidity together
during a sell-side shock. Market: ABIDES-NG `rmsc04` configuration, one simulated morning (09:30-10:20), three RL market
makers plus noise, value, momentum and rule-based market-maker agents. A shock agent sells at minute 20 with a size equal
to 0.25, 0.5 or 0.75 times the visible bid depth just before the shock; each shocked run is paired with a no-shock run of
the same seed (seeds 1-20).

Files: `evaluations/*.csv` (one per policy family), `final_summary.csv` (paired effects), `training_logs/` (MAPPO training).

Key columns in the evaluation files: `seed`, `shock`, `shock_frac`, `shock_target`, `shock_filled`, `who` (PPO_1..3 or
OBSERVER), `sim_time_s` (seconds after open), `action`, `inventory`, `n_open_orders`, `best_bid`, `best_ask`,
`spread_cents`, `bid_depth`, `ask_depth`. Prices are in cents. The OBSERVER rows (every 5 s) are the market measurements.

Limitations: synthetic data, default rmsc04 calibration (not calibrated to LOBSTER data), barely trained policies.
Add a license before making the repository public.
"""

MODEL_CARD = """---
tags:
- reinforcement-learning
- market-making
---
# Trained market-maker policies (research prototypes)

- `independent_ppo/`: three Stable-Baselines3 PPO policies (one per agent), alternately trained against frozen peers.
- `mappo_team_reward/team2.pt`: shared actor + centralized critic, team profit reward (PyTorch state dicts).
- `mappo_individual_reward/individual2.pt`: same architecture, individual reward (control group).

Action space (6): withdraw both, quote both tight, quote both wide, bid only, ask only, keep orders. Observation: 7 features.

These are small research prototypes trained for 128-200 short episodes on CPU. They are NOT trained trading strategies;
the evaluation found them close to random in behavior. Do not use them for trading.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    api = HfApi()
    for repo_name, repo_type, files, card in (
        ("abides-mm-shock-evaluations", "dataset", DATASET_FILES, DATASET_CARD),
        ("abides-mm-shock-models", "model", MODEL_FILES, MODEL_CARD),
    ):
        repo_id = f"{args.user}/{repo_name}"
        api.create_repo(repo_id, repo_type=repo_type, private=args.private, exist_ok=True)
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo_id, repo_type=repo_type)
        for local, remote in files.items():
            if not local.exists():
                print(f"  skipping (not found): {local}")
                continue
            api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=repo_id, repo_type=repo_type)
            print(f"  uploaded {local.name} -> {repo_id}/{remote}")
        print(f"Done: https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}")


if __name__ == "__main__":
    main()