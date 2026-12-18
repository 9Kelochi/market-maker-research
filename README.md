## How to Run the Project

### 1. Setup

Install Python 3.11 or newer, Git, and uv.

```bash
python -m pip install uv
```

Clone the repository:

```bash
git clone https://github.com/9Kelochi/market-maker-research.git
cd market-maker-research
```

### 2. Train the Market-Making Agents

#### Independent PPO

Initialize three independent PPO agents:

```bash
uv run --with stable-baselines3 python ourcode/three_ppo_agents.py
```

Train the agents in a shared market:

```bash
uv run --with stable-baselines3 python ourcode/train_shared_ippo.py --timesteps 128 --rounds 1
```

#### Cooperative MAPPO — Team Reward

```bash
uv run --with stable-baselines3 python ourcode/train_cooperative_mappo.py --episodes 200 --episodes-per-update 5 --inv-penalty 0.001 --reward-mode team --out models/cooperative_mappo/team.pt --log results/mappo_team_rerun_log.csv
```

#### MAPPO — Individual Reward

```bash
uv run --with stable-baselines3 python ourcode/train_cooperative_mappo.py --episodes 200 --episodes-per-update 5 --inv-penalty 0.001 --reward-mode individual --out models/cooperative_mappo/individual.pt --log results/mappo_indiv_rerun_log.csv
```

### 3. Run Market-Shock Experiments

Each policy family is evaluated across 20 random seeds using shock fractions of 0.25, 0.50, and 0.75 relative to pre-shock bid depth.

#### Passive Baseline

```bash
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family passive --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag passive_rerun
```

#### Independent PPO

```bash
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family ippo --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag ippo_rerun
```

#### Cooperative MAPPO — Team Reward

```bash
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family mappo_team --checkpoint models/cooperative_mappo/team.pt --sample --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag mappo_team_rerun
```

#### MAPPO — Individual Reward

```bash
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family mappo_individual --checkpoint models/cooperative_mappo/individual.pt --sample --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag mappo_individual_rerun
```

The `--tag` argument keeps new evaluation datasets separate from the archived results. The `--sample` argument enables categorical action sampling for MAPPO-style agents.

### 4. Analyze the New Experimental Results

```bash
uv run --no-project --with numpy --with pandas --with matplotlib python ourcode/final_analysis.py results/matched_passive_rerun results/matched_ippo_rerun results/matched_mappo_team_rerun results/matched_mappo_individual_rerun --max-seed 20 --frac 0.5 --contrast-frac 0.75 --min-fill 0.95
```

### 5. Reproduce the Archived Research Results

The repository contains the original evaluation datasets. To reproduce the reported statistical analysis without retraining the agents or rerunning the simulations, execute:

```bash
uv run --no-project --with numpy --with pandas --with matplotlib python ourcode/final_analysis.py results/matched_passive results/matched_ippo results/matched_mappo_team results/matched_mappo_individual --max-seed 20 --frac 0.5 --contrast-frac 0.75 --min-fill 0.95
```

### Output Files

The final analysis generates:

- `results/final_summary.csv` — statistical results, confidence intervals, and eligible seed counts.
- `results/final_comparison.png` — liquidity metrics and depth-shock dose-response visualization.

### Notes

- Trained checkpoints are stored locally under `models/` and are excluded from Git tracking.
- Newly trained models may produce different results from the original checkpoints.
- Running the final analysis overwrites the existing final summary and comparison image.

---

## AI Usage Disclosure

In accordance with course guidelines, AI tools were used but as a supplementary assistant and accounted for less than 20 percent  of the overall project work. All core research design, experimental implementation, data execution, statistical analysis, and final interpretations were completed, verified, and authored by the project team.

**Where AI was used:**
- **Code organization:** Assisted with organizing and cleaning up existing project scripts before uploading them to GitHub.
- **Code review & boilerplate assistance:** Assisting with CLI argument parsing, debugging minor syntax or formatting issues, and reviewing docstrings/comments across scripts.
- **Documentation & editing:** Polishing wording and structure for the `README.md`, Hugging Face dataset/model cards, progress updates, and presentation speaking notes.
- **Concept clarification:** Reviewing and  verifying terminology for the literature and methodology sections.
- **Smoke test**: All smoke tests were generated with AI assistance and reviewed and verified by the project team to ensure they aligned with the project's requirements and functionality.

**What was completed directly by the team:**
- Formulating the research question, hypothesis, and depth-matched shock protocol.
- Building, running, and debugging the ABIDES-NG (`rmsc04`) simulations, IPPO and event-driven CTDE MAPPO training pipelines, and `n = 20` seed evaluation sweeps.
- Executing all paired statistical analyses, generating all figures and confidence intervals, and authoring the final paper and presentation conclusions.
- Developing and testing market-making agents.
- Conducting market-shock experiments.
- Configuring training parameters and simulation environments.
