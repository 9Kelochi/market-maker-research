## How to Run the Project

The custom research implementation is located in the `ourcode/` directory. ABIDES-NG provides the underlying market simulation. Run the following commands from the repository root (the directory containing `ourcode/`, `results/`, and `pyproject.toml`).

### 1. Setup

Install Python 3.11 or newer, Git, and [uv](https://docs.astral.sh/uv/) if they are not already installed.

```bash
git clone https://github.com/9Kelochi/market-maker-research.git
cd market-maker-research
```

If uv is not installed, it can also be installed with `python -m pip install uv`.

### 2. Reproduce the reported results (recommended for grading)

The repository includes the archived evaluation data for all four policy families. No model training, trained checkpoint downloads, or new market simulation is required to regenerate the final statistical analysis.

Run this single command from the repository root:

```bash
uv run --no-project --with numpy --with pandas --with matplotlib python ourcode/final_analysis.py results/matched_passive results/matched_ippo results/matched_mappo_team results/matched_mappo_individual --max-seed 20 --frac 0.5 --contrast-frac 0.75 --min-fill 0.95
```

The script prints the paired shock-minus-no-shock statistics and direct policy comparisons, and regenerates:

- `results/final_summary.csv` — mean effects, nominal 95% confidence intervals, and eligible seed counts.
- `results/final_comparison.png` — the primary liquidity metrics and depth-shock dose-response plot.

These generated files overwrite the files at the same paths in your local checkout; keep a backup if you want to preserve the archived copies.

### 3. Optional: Run new simulations

To test the simulation pipeline without any trained checkpoints, run a one-seed passive-baseline experiment:

```bash
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family passive --seeds 1 --fractions 0.5 --tag passive_smoke
```

This saves a new result in `results/matched_passive_smoke/evaluation.csv` without overwriting the archived dataset.

The trained checkpoints under `models/` are excluded from Git tracking. To evaluate the learned policies, obtain the original checkpoints separately or train new models with the scripts below. The following are example training commands; new training runs are not guaranteed to reproduce the exact archived checkpoints.

```bash
uv run --with stable-baselines3 python ourcode/three_ppo_agents.py
uv run --with stable-baselines3 python ourcode/train_shared_ippo.py --timesteps 128 --rounds 1
uv run --with stable-baselines3 python ourcode/train_cooperative_mappo.py --episodes 200 --episodes-per-update 5 --inv-penalty 0.001 --reward-mode team --out models/cooperative_mappo/team.pt --log results/mappo_team_rerun_log.csv
uv run --with stable-baselines3 python ourcode/train_cooperative_mappo.py --episodes 200 --episodes-per-update 5 --inv-penalty 0.001 --reward-mode individual --out models/cooperative_mappo/individual.pt --log results/mappo_indiv_rerun_log.csv
```

After obtaining or training the checkpoints, use these commands to run new 20-seed evaluations with the three reported relative shock fractions. The `--tag` argument keeps the rerun separate from the archived results.

```bash
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family passive --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag passive_rerun
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family ippo --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag ippo_rerun
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family mappo_team --checkpoint models/cooperative_mappo/team.pt --sample --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag mappo_team_rerun
uv run --with stable-baselines3 python ourcode/run_matched_shock.py --family mappo_individual --checkpoint models/cooperative_mappo/individual.pt --sample --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --fractions 0.25 0.5 0.75 --tag mappo_individual_rerun
```

The optional `--sample` flag uses categorical action sampling for MAPPO-style agents. For argmax evaluation, omit it. A new evaluation or training run may differ from the archived results; the command in Section 2 is the recommended way to reproduce the reported analysis.

To analyze the newly generated datasets, run:

```bash
uv run --no-project --with numpy --with pandas --with matplotlib python ourcode/final_analysis.py results/matched_passive_rerun results/matched_ippo_rerun results/matched_mappo_team_rerun results/matched_mappo_individual_rerun --max-seed 20 --frac 0.5 --contrast-frac 0.75 --min-fill 0.95
```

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
