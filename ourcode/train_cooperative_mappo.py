"""Cooperative MAPPO-style prototype for the existing ABIDES-NG market-maker project.

Three market makers interact with ONE ABIDES kernel. Each actor decision sees
only that agent's 7-feature market/inventory observation. A centralized critic
receives the latest observed state of all three agents (plus availability and
active-agent indicators). Agents share policy parameters and a TEAM P&L reward.

This is an event-driven, parameter-sharing CTDE PPO prototype, wakeups are
asynchronous and the critic's other-agent observations can be stale. It is NOT
an implementation of the complete standard synchronous MAPPO algorithm.

From the ABIDES-NG repository root:
    uv run --with stable-baselines3 python ourcode/train_cooperative_mappo.py --episodes 200 --episodes-per-update 5 --inv-penalty 0.001 --holdout 5 --log results/mappo_team_log.csv --out models/cooperative_mappo/team.pt

Outputs:
    models/cooperative_mappo/team_actor_critic.pt
"""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from abides_core import Kernel
from abides_core.messaging.generators import ConstantTimeGenerator
from abides_core.utils import str_to_ns
from abides_gym.experimental_agents.financial_gym_agent import FinancialGymAgent
from abides_markets.configs import rmsc04
from abides_markets.utils import config_add_agents

import config as C
from train_market_maker_ppo import MarketMakingEnv


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "cooperative_mappo" / "team_actor_critic.pt"
N_AGENTS = 3
N_ACTIONS = 6
OBS_DIM = 7
CENTRAL_DIM = N_AGENTS * OBS_DIM + N_AGENTS + N_AGENTS
STARTING_CASH_CENTS = 10_000_000
SHARES_PER_ORDER = 10
STEP_SECONDS = 60
# Match the per-agent reward scale used by the earlier PPO experiments.
REWARD_SCALE = N_AGENTS * SHARES_PER_ORDER * (6.5 * 3600 / STEP_SECONDS)
OBS_SCALE = np.array([50, 1, 100, 100, 100, 100, 100], dtype=np.float32)
MAX_INVENTORY = 50


class UniformRandomPolicy:
    """Baseline for the held-out check: picks each of the 6 actions with equal probability."""

    def choose_action(self, local_observation, central_state):
        return int(np.random.randint(N_ACTIONS)), float(np.log(1.0 / N_ACTIONS)), 0.0


class IdentifiedGymAgent(FinancialGymAgent):
    """Identify which agent caused the ABIDES runner to pause."""

    def act_on_wakeup(self):
        return {"agent_id": self.id, "raw_state": super().act_on_wakeup()}


class SharedActorCentralCritic(nn.Module):
    """Decentralized shared actor, centralized critic (CTDE)."""

    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(OBS_DIM, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, N_ACTIONS),
        )
        self.critic = nn.Sequential(
            nn.Linear(CENTRAL_DIM, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    @torch.no_grad()
    def choose_action(self, local_observation, central_state):
        local = torch.as_tensor(local_observation, dtype=torch.float32)
        global_state = torch.as_tensor(central_state, dtype=torch.float32)
        distribution = Categorical(logits=self.actor(local))
        action = distribution.sample()
        log_prob = distribution.log_prob(action)
        value = self.critic(global_state).squeeze(-1)
        return int(action.item()), float(log_prob.item()), float(value.item())


def normalize_observation(raw_observation):
    values = np.asarray(raw_observation, dtype=np.float32).reshape(-1)
    if values.size != OBS_DIM:
        raise ValueError(f"Expected {OBS_DIM} observation features; got {values.size}")
    values = np.nan_to_num(values / OBS_SCALE, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.clip(values, -10.0, 10.0)


def central_observation(latest_observations, seen, active_agent):
    active = np.zeros(N_AGENTS, dtype=np.float32)
    active[active_agent] = 1.0
    return np.concatenate([latest_observations.flatten(), seen, active]).astype(np.float32)


def last_trade_price(raw_state):
    """Use the most recent transaction price (ABIDES prices are in cents)."""
    for state in reversed(raw_state):
        market_data = state.get("parsed_mkt_data", [])
        if market_data:
            price = market_data[-1].get("last_transaction")
            if price is not None and float(price) > 0:
                return float(price)
    return None


def terminal_trade_price(agents, previous_price):
    """Use the newest observed market-data price at simulation close."""
    latest_time, latest_price = -1, previous_price
    for agent in agents:
        data = agent.parsed_mkt_data
        price = data.get("last_transaction")
        timestamp = data.get("exchange_ts")
        if price is not None and float(price) > 0 and timestamp is not None:
            if int(timestamp) > latest_time:
                latest_time, latest_price = int(timestamp), float(price)
    return latest_price


def team_wealth(agents, last_price_cents):
    return sum(
        float(agent.get_holdings("CASH"))
        + float(agent.get_holdings("ABM")) * last_price_cents
        for agent in agents
    )


def build_simulation(seed):
    """Reuse the same short-market configuration as the shared-IPPO trainer."""
    config = rmsc04.build_config(
        seed=seed,
        end_time=C.END_TIME,  # same full rmsc04 market as evaluate_agents.py
        book_logging=False,
        log_orders=False,
    )
    initial_id = len(config["agents"])
    agents = [
        IdentifiedGymAgent(
            id=initial_id + i,
            symbol="ABM",
            name=f"COOP_MAPPO_{i + 1}",
            type="CooperativeMAPPOPrototype",
            starting_cash=STARTING_CASH_CENTS,
            first_interval=str_to_ns("00:05:00"),
            wakeup_interval_generator=ConstantTimeGenerator(
                step_duration=str_to_ns("60s")
            ),
            state_buffer_length=4,
            market_data_buffer_length=5,
            random_state=np.random.RandomState(900 + i),
            log_orders=False,
        )
        for i in range(N_AGENTS)
    ]
    config = config_add_agents(config, agents, np.random.RandomState(1000))
    kernel = Kernel(
        agents=config["agents"],
        random_state=config["random_state_kernel"],
        start_time=config["start_time"],
        stop_time=config["stop_time"],
        agent_latency_model=config["agent_latency_model"],
        default_computation_delay=config["default_computation_delay"],
        oracle=config["oracle"],
        runner_hook=agents[0],
    )
    return kernel, agents


def play_episode(model, seed, reward_mode="team", inv_penalty=0.0, reward_type="pnl", reward_clip=0.0):
    """Sample on-policy transitions from three agents sharing one order book.

    reward_mode: "team"       -> every transition is rewarded with the TEAM's wealth change over the interval
                                 until the next agent wakes (the intervals tile the whole episode).
                 "individual" -> each agent is credited with ITS OWN wealth change between its own consecutive
                                 decisions (delayed credit; an agent's fills usually happen while other agents act).
    reward_type: "pnl"  -> raw marked-to-market wealth change (includes price-jump exposure of held inventory)
                 "edge" -> wealth change minus inventory x price change, i.e. only the trading/spread profit
    Returns samples, action counts, team P&L in dollars, and a stats dict.
    """
    kernel, agents = build_simulation(seed)
    adapters = [MarketMakingEnv() for _ in agents]
    by_id = {agent.id: i for i, agent in enumerate(agents)}

    latest = np.zeros((N_AGENTS, OBS_DIM), dtype=np.float32)
    seen = np.zeros(N_AGENTS, dtype=np.float32)
    actions_taken = Counter()
    samples = []
    final_price = None
    individual = reward_mode == "individual"
    scale = REWARD_SCALE / N_AGENTS if individual else REWARD_SCALE
    edge_total = 0.0          # trading profit excluding price-move exposure, in cents
    inv_sum = 0.0
    prev = [None] * N_AGENTS  # individual mode: (sample index, wealth, holdings, price) at the agent's last decision

    def finish(cents, inventory_now, n_scope):
        r = cents / scale
        if inv_penalty:
            r -= inv_penalty * inventory_now / (MAX_INVENTORY * n_scope)
        if reward_clip:
            r = float(np.clip(r, -reward_clip, reward_clip))
        return float(r)

    kernel.initialize()
    try:
        event = kernel.runner()
        while not event["done"]:
            payload = event["result"]
            index = by_id[payload["agent_id"]]
            raw_state = payload["raw_state"]
            adapter = adapters[index]

            # raw_state_to_info updates the quote prices used by the action mapper.
            adapter.raw_state_to_info(deepcopy(raw_state))
            observation = normalize_observation(
                adapter.raw_state_to_state(deepcopy(raw_state))
            )
            latest[index] = observation
            seen[index] = 1.0
            global_state = central_observation(latest, seen, index)

            price_now = last_trade_price(raw_state)
            if price_now is None:
                raise RuntimeError("No recent trade price in ABIDES market data")
            scope = [agents[index]] if individual else agents
            wealth_before = team_wealth(scope, price_now)
            hold_before = sum(float(a.get_holdings("ABM")) for a in scope)
            inv_sum += sum(abs(float(a.get_holdings("ABM"))) for a in agents) / N_AGENTS

            if individual and prev[index] is not None:
                # credit this agent for everything that happened to ITS account since its own last decision
                k, w0, h0, p0 = prev[index]
                cents = wealth_before - w0
                edge = cents - h0 * (price_now - p0)
                edge_total += edge
                samples[k]["reward"] = finish(edge if reward_type == "edge" else cents,
                                              abs(float(agents[index].get_holdings("ABM"))), 1)

            action, log_prob, value = model.choose_action(observation, global_state)
            commands = adapter._map_action_space_to_ABIDES_SIMULATOR_SPACE(action)
            actions_taken[adapter.ACTION_NAMES[action]] += 1

            next_event = kernel.runner((agents[index], commands))
            done = bool(next_event["done"])
            if done:
                price_after = terminal_trade_price(agents, price_now)
            else:
                price_after = last_trade_price(next_event["result"]["raw_state"])
                if price_after is None:
                    price_after = price_now
            final_price = price_after

            reward = 0.0
            if individual:
                prev[index] = (len(samples), wealth_before, hold_before, price_now)
            else:
                cents = team_wealth(agents, price_after) - wealth_before
                edge = cents - hold_before * (price_after - price_now)
                edge_total += edge
                inv_after = sum(abs(float(a.get_holdings("ABM"))) for a in agents)
                reward = finish(edge if reward_type == "edge" else cents, inv_after, N_AGENTS)
            samples.append({
                "local": observation.copy(),
                "central": global_state.copy(),
                "action": action,
                "log_prob": log_prob,
                "value": value,
                "reward": reward,
                "done": done,
            })
            event = next_event
    finally:
        kernel.terminate()
        for adapter in adapters:
            adapter.close()

    if final_price is None:
        raise RuntimeError("No market-maker decisions occurred in this episode")
    if individual:                       # close out each agent's last open credit at the final price
        for i, pv in enumerate(prev):
            if pv is not None:
                k, w0, h0, p0 = pv
                cents = team_wealth([agents[i]], final_price) - w0
                edge = cents - h0 * (final_price - p0)
                edge_total += edge
                samples[k]["reward"] = finish(edge if reward_type == "edge" else cents,
                                              abs(float(agents[i].get_holdings("ABM"))), 1)
    pnl_dollars = (
        team_wealth(agents, final_price) - N_AGENTS * STARTING_CASH_CENTS
    ) / 100.0
    stats = {"edge_dollars": edge_total / 100.0, "avg_abs_inventory": inv_sum / len(samples),
             "withdraw_share": actions_taken.get("WITHDRAW_BOTH", 0) / len(samples)}
    return samples, actions_taken, pnl_dollars, stats


def generalized_advantages(samples, gamma=0.99, gae_lambda=0.95):
    """GAE over the event stream, with zero bootstrap at episode end."""
    advantage = 0.0
    for t in range(len(samples) - 1, -1, -1):
        current = samples[t]
        next_value = samples[t + 1]["value"] if t + 1 < len(samples) else 0.0
        live = 0.0 if current["done"] else 1.0
        delta = current["reward"] + gamma * live * next_value - current["value"]
        advantage = delta + gamma * gae_lambda * live * advantage
        current["advantage"] = advantage
        current["return"] = advantage + current["value"]


def ppo_update(model, optimizer, samples, epochs=3, batch_size=64, clip=0.2, huber=False):
    """Clipped PPO policy loss plus centralized critic value regression."""
    local = torch.as_tensor(np.stack([s["local"] for s in samples]))
    central = torch.as_tensor(np.stack([s["central"] for s in samples]))
    actions = torch.as_tensor([s["action"] for s in samples], dtype=torch.long)
    old_logp = torch.as_tensor([s["log_prob"] for s in samples], dtype=torch.float32)
    returns = torch.as_tensor([s["return"] for s in samples], dtype=torch.float32)
    advantages = torch.as_tensor([s["advantage"] for s in samples], dtype=torch.float32)
    if len(samples) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    last_loss = 0.0
    for _ in range(epochs):
        order = torch.randperm(len(samples))
        for inds in order.split(batch_size):
            dist = Categorical(logits=model.actor(local[inds]))
            new_logp = dist.log_prob(actions[inds])
            ratio = torch.exp(new_logp - old_logp[inds])
            p1 = ratio * advantages[inds]
            p2 = ratio.clamp(1.0 - clip, 1.0 + clip) * advantages[inds]
            actor_loss = -torch.minimum(p1, p2).mean()
            predicted_value = model.critic(central[inds]).squeeze(-1)
            value_loss = torch.nn.functional.smooth_l1_loss if huber else torch.nn.functional.mse_loss
            critic_loss = value_loss(predicted_value, returns[inds])
            loss = actor_loss + 0.5 * critic_loss - 0.01 * dist.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            last_loss = float(loss.detach().item())
    return last_loss


def holdout_check(model, n, reward_mode, inv_penalty, reward_type="pnl", reward_clip=0.0):
    """Trained vs uniform-random play on episodes the policy never trained on (same seeds for both)."""
    out = {}
    for name, policy in (("trained", model), ("uniform random", UniformRandomPolicy())):
        pnl, edge, inv, wd = [], [], [], []
        for i in range(n):
            _, _, p, st = play_episode(policy, 1000 + i, reward_mode, inv_penalty, reward_type, reward_clip)
            pnl.append(p); edge.append(st["edge_dollars"]); inv.append(st["avg_abs_inventory"]); wd.append(st["withdraw_share"])
        out[name] = (pnl, edge)
        print(f"  {name:15s}: team P&L mean ${np.mean(pnl):8.2f} median ${np.median(pnl):8.2f} | "
              f"trading edge mean ${np.mean(edge):7.2f} median ${np.median(edge):7.2f} | "
              f"avg |inventory| {np.mean(inv):5.1f} sh | withdraw share {np.mean(wd):.2f}  (n={n})", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--episodes-per-update", type=int, default=1,
                        help="collect this many episodes before each PPO update (more samples = less noisy updates)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--inv-penalty", type=float, default=0.0,
                        help="reward penalty per unit of |inventory|/50 (try 0.001); 0 = original reward")
    parser.add_argument("--reward-type", choices=["pnl", "edge"], default="pnl",
                        help="edge = trading profit without the price-move exposure of held inventory (much less noisy)")
    parser.add_argument("--reward-clip", type=float, default=0.0, help="clip scaled rewards to +/- this value (try 1.0); 0 = off")
    parser.add_argument("--robust", action="store_true", help="Huber critic loss (less sensitive to outlier episodes)")
    parser.add_argument("--holdout", type=int, default=0,
                        help="after training, run this many unseen episodes for trained vs uniform-random play")
    parser.add_argument("--reward-mode", choices=["team", "individual"], default="team",
                        help="team = shared team P&L (MAPPO); individual = own P&L (ablation with the same shared actor)")
    parser.add_argument("--out", type=Path, default=MODEL_PATH, help="checkpoint path")
    parser.add_argument("--log", type=Path, default=None, help="CSV of per-episode stats (learning curve)")
    args = parser.parse_args()
    if args.episodes < 1 or args.epochs < 1:
        parser.error("episodes and epochs must be positive")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = SharedActorCentralCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_rows = []
    print("Training 3 cooperative PPO actors with one centralized critic")
    episode = 0
    while episode < args.episodes:
        batch, pending = [], []
        for _ in range(args.episodes_per_update):
            if episode >= args.episodes:
                break
            # policy stays fixed while collecting (on-policy PPO); GAE is computed per episode
            samples, actions, pnl, stats = play_episode(model, args.seed + episode, args.reward_mode, args.inv_penalty,
                                                        args.reward_type, args.reward_clip)
            generalized_advantages(samples)
            batch += samples
            pending.append({"episode": episode + 1, "decisions": len(samples), "team_pnl_dollars": pnl,
                            "mean_reward": float(np.mean([x["reward"] for x in samples])),
                            "edge_dollars": stats["edge_dollars"], "avg_abs_inventory": stats["avg_abs_inventory"],
                            "reward_mode": args.reward_mode, **{f"n_{k}": v for k, v in actions.items()}})
            if episode == 0:   # observation sanity check: values stuck at +/-10 mean OBS_SCALE is wrong
                L = np.stack([x["local"] for x in samples])
                print("  normalized obs min:", np.round(L.min(0), 2), " max:", np.round(L.max(0), 2), flush=True)
            episode += 1
        loss = ppo_update(model, optimizer, batch, epochs=args.epochs, huber=args.robust)
        for row in pending:
            row["loss"] = loss
            log_rows.append(row)
            print(f"Episode {row['episode']}/{args.episodes} | decisions={row['decisions']} | "
                  f"team_PnL=${row['team_pnl_dollars']:.2f} | loss={loss:.5f}", flush=True)

    torch.save({
        "actor": model.actor.state_dict(),
        "critic": model.critic.state_dict(),
        "n_agents": N_AGENTS,
        "obs_dim": OBS_DIM,
        "central_dim": CENTRAL_DIM,
        "action_names": MarketMakingEnv.ACTION_NAMES,
        "prototype": True,
        "training_episodes": args.episodes,
        "seed": args.seed,
        "reward_mode": args.reward_mode,
        "episodes_per_update": args.episodes_per_update,
        "inv_penalty": args.inv_penalty,
        "reward_type": args.reward_type,
        "reward_clip": args.reward_clip,
    }, args.out)
    if args.log:
        import pandas as pd
        args.log.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(log_rows).to_csv(args.log, index=False)
        print(f"Wrote training log: {args.log}")
    print(f"\nSaved cooperative MAPPO-style prototype: {args.out}")
    if args.holdout:
        print("\nHeld-out check (episodes never used for training):")
        holdout_check(model, args.holdout, args.reward_mode, args.inv_penalty, args.reward_type, args.reward_clip)
    print("Judge learning by the learning curve and the held-out check, not by a single episode.")


if __name__ == "__main__":
    main()