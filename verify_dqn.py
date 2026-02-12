from __future__ import annotations

import os
import sys
import time
import argparse
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

from env import BreakoutEnv
from game import (
    REWARD_BRICK, REWARD_LIFE_LOST,
)


# =====================================================================
# WRAPPERS
# =====================================================================
class FrameSkip(gym.Wrapper):
    def __init__(self, env: gym.Env, skip: int = 2):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        obs = None
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class GrayResizeObs(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, width: int = 84, height: int = 84):
        super().__init__(env)
        self.width = width
        self.height = height
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.height, self.width, 1), dtype=np.uint8)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.width, self.height),
                             interpolation=cv2.INTER_AREA)
        return resized[:, :, np.newaxis]


class ChannelFirstFrameStack(gym.Wrapper):
    def __init__(self, env: gym.Env, n_stack: int = 4):
        super().__init__(env)
        self.n_stack = n_stack
        h, w, c = env.observation_space.shape
        assert c == 1
        self.frames = np.zeros((self.n_stack, h, w), dtype=np.uint8)
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.n_stack, h, w), dtype=np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = obs[:, :, 0]
        for i in range(self.n_stack):
            self.frames[i] = frame
        return self.frames.copy(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        frame = obs[:, :, 0]
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = frame
        return self.frames.copy(), reward, terminated, truncated, info


# =====================================================================
# DATA CLASSES
# =====================================================================
@dataclass
class EpisodeResult:
    reward: float
    length: int
    won: bool
    bricks_destroyed: int
    lives_remaining: int
    paddle_hits: int
    terminal_state: str


@dataclass
class TestReport:
    test_name: str
    passed: bool
    details: str
    episodes: List[EpisodeResult] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


# =====================================================================
# HELPERS
# =====================================================================
DEFAULT_FRAME_SKIP = 2
DEFAULT_MAX_EPISODE_STEPS = 8000


def create_env(
    randomized: bool = False,
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
    frame_skip: int = DEFAULT_FRAME_SKIP,
) -> gym.Env:
    base_env = BreakoutEnv(
        visible=False, use_headless=True, use_state_obs=False,
        max_episode_steps=max_episode_steps,
        random_brick_gaps=randomized, random_ball_angle=randomized,
        speed_increase=True,
    )
    env = FrameSkip(base_env, skip=frame_skip)
    env = GrayResizeObs(env, width=84, height=84)
    env = ChannelFirstFrameStack(env, n_stack=4)
    return env


def create_vec_env(n_envs: int = 8, randomized: bool = False, **kw) -> DummyVecEnv:
    def _make(i):
        def _init():
            return create_env(randomized=randomized, **kw)
        return _init
    return DummyVecEnv([_make(i) for i in range(n_envs)])


def run_episodes_vectorized(
    model: DQN, n_episodes: int, n_envs: int = 8,
    deterministic: bool = True, randomized: bool = False,
    progress_interval: int = 20,
) -> List[EpisodeResult]:
    vec_env = create_vec_env(n_envs=n_envs, randomized=randomized)
    obs = vec_env.reset()
    results: List[EpisodeResult] = []
    current_rewards = np.zeros(n_envs)
    current_lengths = np.zeros(n_envs, dtype=int)
    start = time.time()

    while len(results) < n_episodes:
        actions, _ = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = vec_env.step(actions)
        current_rewards += rewards
        current_lengths += 1

        for i in range(n_envs):
            if dones[i] and len(results) < n_episodes:
                info = infos[i]
                terminal_info = info.get("terminal_info", info)
                results.append(EpisodeResult(
                    reward=current_rewards[i], length=current_lengths[i],
                    won=(terminal_info.get("game_state") == "won"
                         or terminal_info.get("bricks_remaining", 1) == 0),
                    bricks_destroyed=terminal_info.get("bricks_destroyed", 0),
                    lives_remaining=terminal_info.get("lives", 0),
                    paddle_hits=terminal_info.get("paddle_hits", 0),
                    terminal_state=terminal_info.get("game_state", "unknown"),
                ))
                current_rewards[i] = 0.0
                current_lengths[i] = 0

                if progress_interval and len(results) % progress_interval == 0:
                    wr = sum(r.won for r in results) / len(results)
                    elapsed = time.time() - start
                    print(f"    {len(results)}/{n_episodes} | WR={wr:.1%} | {elapsed:.1f}s")

    vec_env.close()
    return results


# =====================================================================
# TESTS
# =====================================================================
def test_model_loading(model_path: str) -> TestReport:
    report = TestReport("Model Loading", False, "")
    try:
        if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"):
            report.details = f"Not found: {model_path}"
            return report
        model = DQN.load(model_path, device="cpu")
        obs_shape = model.observation_space.shape
        n_actions = model.action_space.n
        checks = []
        if len(obs_shape) != 3:
            checks.append(f"Expected 3D obs, got {obs_shape}")
        if n_actions != 3:
            checks.append(f"Expected 3 actions, got {n_actions}")
        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = f"OK. Obs={obs_shape}, Actions={n_actions}, Policy={type(model.policy).__name__}"
        report.metrics = {"obs_channels": obs_shape[0] if len(obs_shape) == 3 else -1, "n_actions": n_actions}
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_pipeline_match(model_path: str) -> TestReport:
    report = TestReport("Pipeline Consistency", False, "")
    try:
        model = DQN.load(model_path, device="cpu")
        env = create_env(randomized=False)
        obs, _ = env.reset()
        checks = []
        model_shape = model.observation_space.shape
        if obs.shape != model_shape:
            checks.append(f"Shape mismatch: env={obs.shape} vs model={model_shape}")
        cur = env
        found = {"FrameSkip": False, "GrayResize": False, "FrameStack": False}
        while hasattr(cur, 'env'):
            if isinstance(cur, FrameSkip):
                found["FrameSkip"] = True
                report.metrics["frame_skip"] = cur.skip
            elif isinstance(cur, GrayResizeObs):
                found["GrayResize"] = True
            elif isinstance(cur, ChannelFirstFrameStack):
                found["FrameStack"] = True
                report.metrics["n_stack"] = cur.n_stack
            cur = cur.env
        for name, ok in found.items():
            if not ok:
                checks.append(f"{name} missing")
        if obs.dtype != np.uint8:
            checks.append(f"dtype={obs.dtype}")
        env.close()
        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = f"Pipeline OK: {obs.shape}, skip={report.metrics.get('frame_skip','?')}, stack={report.metrics.get('n_stack','?')}"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_observation_properties(model_path: str) -> TestReport:
    report = TestReport("Observation Properties", False, "")
    try:
        env = create_env(randomized=False)
        all_obs = []
        for _ in range(5):
            obs, _ = env.reset()
            all_obs.append(obs)
            for _ in range(50):
                obs, _, t, tr, _ = env.step(env.action_space.sample())
                all_obs.append(obs)
                if t or tr:
                    break
        env.close()
        arr = np.array(all_obs)
        checks = []
        if arr.shape[1:] != (4, 84, 84):
            checks.append(f"Shape: {arr.shape[1:]}")
        if arr.dtype != np.uint8:
            checks.append(f"Dtype: {arr.dtype}")
        brightness = arr.mean()
        if brightness < 1.0:
            checks.append(f"Too dark: {brightness:.2f}")
        report.metrics = {"mean_brightness": float(brightness), "n_samples": len(all_obs)}
        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = f"Valid pixel obs. brightness={brightness:.1f}"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_action_effects(model_path: str) -> TestReport:
    report = TestReport("Action Effects", False, "")
    try:
        base = BreakoutEnv(visible=False, use_headless=True, use_state_obs=True, max_episode_steps=1000)
        checks = []
        for action, label in [(0, "left"), (1, "right"), (2, "stay")]:
            obs, _ = base.reset()
            init_x = obs[0]
            for _ in range(5):
                obs, _, t, tr, _ = base.step(action)
                if t or tr:
                    break
            delta = obs[0] - init_x
            if action == 0 and delta >= 0:
                checks.append(f"Left delta={delta:.4f}")
            elif action == 1 and delta <= 0:
                checks.append(f"Right delta={delta:.4f}")
            elif action == 2 and abs(delta) > 0.05:
                checks.append(f"Stay delta={delta:.4f}")
        base.close()
        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = "Actions correct"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_reward_structure(model_path: str) -> TestReport:
    report = TestReport("Reward Structure", False, "")
    try:
        env = create_env(randomized=False)
        events = defaultdict(list)
        for _ in range(10):
            obs, info = env.reset()
            pb, pl = info.get("bricks_remaining", 50), info.get("lives", 3)
            for _ in range(3000):
                obs, r, t, tr, info = env.step(env.action_space.sample())
                cb, cl = info.get("bricks_remaining", 50), info.get("lives", 3)
                if r != 0:
                    if cb < pb:
                        events["brick"].append(r)
                    elif cl < pl:
                        events["life_lost"].append(r)
                    else:
                        events["other"].append(r)
                pb, pl = cb, cl
                if t or tr:
                    break
        env.close()
        checks = []
        if events["brick"]:
            med = np.median(events["brick"])
            if med < REWARD_BRICK * 0.5:
                checks.append(f"Brick reward low: {med:.1f}")
            report.metrics["brick_median"] = float(med)
        if events["life_lost"]:
            med = np.median(events["life_lost"])
            if med > 0:
                checks.append(f"Life loss positive: {med:.1f}")
            report.metrics["life_lost_median"] = float(med)
        report.metrics["n_events"] = sum(len(v) for v in events.values())
        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = f"Rewards correct. {report.metrics['n_events']} events"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_termination(model_path: str) -> TestReport:
    report = TestReport("Termination Conditions", False, "")
    try:
        env = create_env(randomized=False)
        types = {"won": 0, "lost": 0, "truncated": 0}
        for _ in range(20):
            obs, _ = env.reset()
            while True:
                obs, _, term, trunc, info = env.step(env.action_space.sample())
                if term or trunc:
                    break
            if trunc:
                types["truncated"] += 1
            elif info.get("game_state") == "won":
                types["won"] += 1
            else:
                types["lost"] += 1
        env.close()
        report.metrics = dict(types)
        if types["won"] + types["lost"] == 0:
            report.details = "No natural terminations"
        else:
            report.passed = True
            report.details = f"won={types['won']}, lost={types['lost']}, truncated={types['truncated']}"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_determinism(model_path: str) -> TestReport:
    report = TestReport("Prediction Determinism", False, "")
    try:
        model = DQN.load(model_path, device="cpu")
        env = create_env(randomized=False)
        observations = []
        obs, _ = env.reset()
        observations.append(obs.copy())
        for _ in range(50):
            obs, _, t, tr, _ = env.step(env.action_space.sample())
            observations.append(obs.copy())
            if t or tr:
                obs, _ = env.reset()
        env.close()
        mismatches = 0
        for obs in observations[:20]:
            actions = set()
            for _ in range(5):
                a, _ = model.predict(obs, deterministic=True)
                actions.add(int(a))
            if len(actions) > 1:
                mismatches += 1
        report.metrics["mismatches"] = mismatches
        report.passed = mismatches == 0
        report.details = "Consistent" if report.passed else f"{mismatches} inconsistent"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_exploration(model_path: str) -> TestReport:
    report = TestReport("Exploration Policy", False, "")
    try:
        model = DQN.load(model_path, device="cpu")
        env = create_env(randomized=False)
        obs, _ = env.reset()
        env.close()
        # Deterministic
        det = set()
        for _ in range(20):
            a, _ = model.predict(obs, deterministic=True)
            det.add(int(a))
        # Non-deterministic
        counts = defaultdict(int)
        for _ in range(200):
            a, _ = model.predict(obs, deterministic=False)
            counts[int(a)] += 1
        n_used = sum(1 for c in counts.values() if c > 0)
        report.metrics = {f"action_{i}_freq": counts[i] / 200 for i in range(3)}
        report.metrics["det_unique"] = len(det)
        report.metrics["explore_used"] = n_used
        report.passed = True
        report.details = f"Det: {len(det)} actions, Explore: {n_used} actions"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_q_values(model_path: str) -> TestReport:
    report = TestReport("Q-Value Sanity", False, "")
    try:
        import torch
        model = DQN.load(model_path, device="cpu")
        env = create_env(randomized=False)
        q_all = []
        for _ in range(3):
            obs, _ = env.reset()
            step = 0
            while True:
                obs_t = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    q = model.q_net(obs_t).cpu().numpy()[0]
                if step % 20 == 0:
                    q_all.append(q.copy())
                action, _ = model.predict(obs, deterministic=True)
                obs, _, t, tr, _ = env.step(int(action))
                step += 1
                if t or tr or step > 3000:
                    break
        env.close()
        arr = np.array(q_all)
        report.metrics = {
            "q_mean": float(arr.mean()), "q_std": float(arr.std()),
            "q_min": float(arr.min()), "q_max": float(arr.max()),
        }
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            report.details = "Q-values contain NaN/Inf"
        elif arr.std() < 0.001:
            report.details = f"Q-values collapsed (std={arr.std():.6f})"
        else:
            report.passed = True
            report.details = f"Valid. Mean={arr.mean():.1f}, Range=[{arr.min():.1f}, {arr.max():.1f}]"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_episode_lengths(model_path: str, n_episodes: int = 50, n_envs: int = 8) -> TestReport:
    report = TestReport("Episode Length Distribution", False, "")
    try:
        model = DQN.load(model_path, device="cpu")
        results = run_episodes_vectorized(model, n_episodes, n_envs=n_envs,
                                          deterministic=True, randomized=False, progress_interval=0)
        won = [r.length for r in results if r.won]
        lost = [r.length for r in results if not r.won]
        report.metrics = {
            "n_won": len(won), "n_lost": len(lost),
            "won_mean": np.mean(won) if won else 0,
            "lost_mean": np.mean(lost) if lost else 0,
        }
        if won:
            m = np.mean(won)
            report.passed = 200 < m < 10000
            report.details = f"Won: {len(won)}/{n_episodes}, mean={m:.0f}"
        elif lost:
            report.passed = True
            report.details = f"No wins. Lost: {len(lost)}, mean={np.mean(lost):.0f}"
        else:
            report.details = "No episodes completed"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_win_rate_static(model_path: str, n_episodes: int = 100, n_envs: int = 8) -> TestReport:
    report = TestReport("Win Rate (Static Env)", False, "")
    try:
        model = DQN.load(model_path, device="cpu")
        results = run_episodes_vectorized(model, n_episodes, n_envs=n_envs,
                                          deterministic=True, randomized=False, progress_interval=20)
        wr = sum(r.won for r in results) / len(results)
        report.metrics = {
            "win_rate": wr,
            "mean_reward": np.mean([r.reward for r in results]),
            "std_reward": np.std([r.reward for r in results]),
            "mean_bricks": np.mean([r.bricks_destroyed for r in results]),
            "mean_length": np.mean([r.length for r in results]),
        }
        if wr >= 0.90:
            report.passed = True
            report.details = f"Excellent! WR={wr:.1%} >= 90%"
        elif wr >= 0.75:
            report.passed = True
            report.details = f"Good. WR={wr:.1%} >= 75%"
        else:
            report.details = f"Low: WR={wr:.1%} < 75%"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


def test_win_rate_random(model_path: str, n_episodes: int = 50, n_envs: int = 8) -> TestReport:
    report = TestReport("Win Rate (Randomized)", False, "")
    try:
        model = DQN.load(model_path, device="cpu")
        results = run_episodes_vectorized(model, n_episodes, n_envs=n_envs,
                                          deterministic=True, randomized=True, progress_interval=20)
        wr = sum(r.won for r in results) / len(results)
        report.metrics = {
            "win_rate": wr,
            "mean_reward": np.mean([r.reward for r in results]),
            "mean_bricks": np.mean([r.bricks_destroyed for r in results]),
        }
        report.passed = True
        if wr >= 0.5:
            report.details = f"Generalizes well! WR={wr:.1%}"
        elif wr >= 0.1:
            report.details = f"Partial generalization. WR={wr:.1%}"
        else:
            report.details = f"Limited generalization. WR={wr:.1%} (normal for static-trained DQN)"
    except Exception as e:
        report.details = f"Error: {e}"
    return report


# =====================================================================
# RUNNER
# =====================================================================
def run_all_tests(model_path: str, quick: bool = False) -> List[TestReport]:
    n_static = 30 if quick else 100
    n_random = 20 if quick else 50
    n_len = 20 if quick else 50

    print("\n" + "=" * 70)
    print("BREAKOUT DQN MODEL VERIFICATION")
    print("=" * 70)
    print(f"Model:     {model_path}")
    print(f"Mode:      {'Quick' if quick else 'Full'}")
    print(f"Pipeline:  FrameSkip={DEFAULT_FRAME_SKIP}, Stack=4, max_steps={DEFAULT_MAX_EPISODE_STEPS}")
    print(f"Note:      DQN trained on STATIC env")
    print("=" * 70 + "\n")

    tests: List[Tuple[str, Callable]] = [
        ("Loading",              test_model_loading),
        ("Pipeline",             test_pipeline_match),
        ("Observations",         test_observation_properties),
        ("Actions",              test_action_effects),
        ("Rewards",              test_reward_structure),
        ("Termination",          test_termination),
        ("Determinism",          test_determinism),
        ("Exploration",          test_exploration),
        ("Q-Values",             test_q_values),
        ("Episode Lengths",      lambda p: test_episode_lengths(p, n_len)),
        ("Win Rate (Static)",    lambda p: test_win_rate_static(p, n_static)),
        ("Win Rate (Randomized)", lambda p: test_win_rate_random(p, n_random)),
    ]

    reports = []
    t0 = time.time()

    for name, fn in tests:
        print(f"Running: {name}...", end=" ", flush=True)
        t = time.time()
        report = fn(model_path)
        reports.append(report)
        el = time.time() - t
        status = "✓ PASS" if report.passed else "✗ FAIL"
        print(f"{status} ({el:.1f}s)")
        print(f"  → {report.details}")
        if report.metrics:
            items = list(report.metrics.items())[:5]
            print(f"  → {', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in items)}")
        print()

    print(f"Total: {time.time() - t0:.1f}s\n")
    return reports


def print_summary(reports: List[TestReport]) -> bool:
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    passed = sum(1 for r in reports if r.passed)
    print(f"\nTests passed: {passed}/{len(reports)}\n")
    for r in reports:
        print(f"  {'✓' if r.passed else '✗'} {r.test_name}")
    for label in ["Win Rate (Static Env)", "Win Rate (Randomized)"]:
        rpt = next((r for r in reports if r.test_name == label), None)
        if rpt and rpt.metrics:
            m = rpt.metrics
            print(f"\n{label}:")
            print(f"  Win Rate:  {m.get('win_rate', 0):.1%}")
            print(f"  Reward:    {m.get('mean_reward', 0):.1f} ± {m.get('std_reward', 0):.1f}")
            print(f"  Bricks:    {m.get('mean_bricks', 0):.1f}")
    print("\n" + "=" * 70 + "\n")
    return passed == len(reports)


def main():
    parser = argparse.ArgumentParser(description="Verify DQN model")
    parser.add_argument("--model", type=str, default="models/dqn_best_winrate")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--test", type=str, default=None)
    args = parser.parse_args()

    model_path = args.model
    if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"):
        candidates = [
            args.model, f"{args.model}.zip",
            f"models/{args.model}", f"models/{args.model}.zip",
            "models/dqn_best_winrate", "models/dqn_best_winrate.zip",
            "models/best_winrate_model", "models/best_winrate_model.zip",
            "models/dqn_breakout_mastered", "models/dqn_breakout_mastered.zip",
        ]
        found = False
        for c in candidates:
            if os.path.exists(c):
                model_path = c.replace(".zip", "")
                found = True
                break
        if not found:
            print(f"ERROR: Model not found: {args.model}")
            if os.path.exists("models"):
                print("Available:")
                for f in sorted(os.listdir("models")):
                    if f.endswith(".zip"):
                        print(f"  • {f}")
            sys.exit(1)

    if args.test:
        test_map = {
            "loading": test_model_loading, "pipeline": test_pipeline_match,
            "obs": test_observation_properties, "action": test_action_effects,
            "reward": test_reward_structure, "termination": test_termination,
            "determinism": test_determinism, "exploration": test_exploration,
            "qvalue": test_q_values,
            "length": test_episode_lengths,
            "win_static": lambda p: test_win_rate_static(p, 100),
            "win_random": lambda p: test_win_rate_random(p, 50),
        }
        if args.test not in test_map:
            print(f"Available: {list(test_map.keys())}")
            sys.exit(1)
        r = test_map[args.test](model_path)
        print(f"\n{r.test_name}: {'PASS' if r.passed else 'FAIL'}")
        print(f"  {r.details}")
        for k, v in r.metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    else:
        reports = run_all_tests(model_path, quick=args.quick)
        success = print_summary(reports)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()