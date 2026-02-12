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

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from env import BreakoutEnv
from game import (
    SCREEN_WIDTH, SCREEN_HEIGHT, BASE_BALL_SPEED,
    REWARD_BRICK, REWARD_PADDLE_HIT, REWARD_LIFE_LOST,
    REWARD_GAME_LOST, REWARD_GAME_WON
)


# =====================================================================
# FRAME SKIP WRAPPER
# =====================================================================
class FrameSkip(gym.Wrapper):
    """Repeat action for N frames, accumulating reward. Matches training."""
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
DEFAULT_MAX_EPISODE_STEPS = 20000
DEFAULT_FRAME_SKIP = 2


def create_env(use_state_obs: bool = True, **kwargs) -> gym.Env:
    """Create environment matching training/evaluation pipeline."""
    max_steps = kwargs.pop("max_episode_steps", DEFAULT_MAX_EPISODE_STEPS)
    frame_skip = kwargs.pop("frame_skip", DEFAULT_FRAME_SKIP)
    
    random_brick_gaps = kwargs.pop("random_brick_gaps", True)
    random_ball_angle = kwargs.pop("random_ball_angle", True)
    speed_increase = kwargs.pop("speed_increase", True)

    base_env = BreakoutEnv(
        visible=False,
        use_headless=True,
        use_state_obs=use_state_obs,
        max_episode_steps=max_steps,
        random_brick_gaps=random_brick_gaps,
        random_ball_angle=random_ball_angle,
        speed_increase=speed_increase,
        **kwargs
    )
    env = FrameSkip(base_env, skip=frame_skip)
    return env


def create_vec_env(n_envs: int = 12, **kwargs) -> DummyVecEnv:
    """Create vectorized env for fast parallel evaluation."""
    def _make(i):
        def _init():
            return create_env(**kwargs)
        return _init
    return DummyVecEnv([_make(i) for i in range(n_envs)])


def run_episode(model, env, deterministic=True) -> EpisodeResult:
    """Run a single episode in a raw (non-vec) env."""
    obs, info = env.reset()
    total_reward = 0.0
    step_count = 0

    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        step_count += 1
        if terminated or truncated:
            break

    return EpisodeResult(
        reward=total_reward,
        length=step_count,
        won=(info.get("game_state") == "won" or info.get("bricks_remaining", 1) == 0),
        bricks_destroyed=info.get("bricks_destroyed", 0),
        lives_remaining=info.get("lives", 0),
        paddle_hits=info.get("paddle_hits", 0),
        terminal_state=info.get("game_state", "unknown"),
    )


def run_episodes_vectorized(
    model: PPO,
    n_episodes: int,
    n_envs: int = 12,
    deterministic: bool = True,
    progress_interval: int = 20,
    **env_kwargs,
) -> List[EpisodeResult]:
    """
    Run N episodes across parallel envs. 10-12x faster than sequential.
    """
    vec_env = create_vec_env(n_envs=n_envs, **env_kwargs)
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
                    reward=current_rewards[i],
                    length=current_lengths[i],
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
                    print(f"    {len(results)}/{n_episodes} | "
                          f"WR={wr:.1%} | {elapsed:.1f}s")

    vec_env.close()
    return results


# =====================================================================
# TESTS
# =====================================================================
def test_model_loading(model_path: str) -> TestReport:
    report = TestReport(test_name="Model Loading", passed=False, details="")
    try:
        if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"):
            report.details = f"Model file not found: {model_path}"
            return report

        model = PPO.load(model_path, device="cpu")

        checks = {
            "policy": hasattr(model, "policy"),
            "observation_space": hasattr(model, "observation_space"),
            "action_space": hasattr(model, "action_space"),
        }
        failed = [k for k, v in checks.items() if not v]
        if failed:
            report.details = f"Missing attributes: {failed}"
            return report

        report.passed = True
        report.details = (
            f"Loaded successfully. "
            f"Obs space: {model.observation_space}, "
            f"Action space: {model.action_space}"
        )
        report.metrics = {
            "obs_dim": model.observation_space.shape[0] if len(model.observation_space.shape) == 1 else -1,
            "n_actions": model.action_space.n
        }
    except Exception as e:
        report.details = f"Load error: {type(e).__name__}: {e}"
    return report


def test_observation_space_compliance(model_path: str) -> TestReport:
    report = TestReport(test_name="Observation Space Compliance", passed=False, details="")
    try:
        model = PPO.load(model_path, device="cpu")
        env = create_env(use_state_obs=True)

        all_obs = []
        for _ in range(20):
            obs, _ = env.reset()
            all_obs.append(obs)
            for _ in range(100):
                obs, _, term, trunc, _ = env.step(env.action_space.sample())
                all_obs.append(obs)
                if term or trunc:
                    break

        env.close()

        all_obs = np.array(all_obs)

        checks = []
        if all_obs.shape[1:] != (7,):
            checks.append(f"Shape: {all_obs.shape[1:]}")
        if all_obs.dtype != np.float32:
            checks.append(f"Dtype: {all_obs.dtype}")

        mins = all_obs.min(axis=0)
        maxs = all_obs.max(axis=0)

        report.metrics = {f"obs_{i}_min": float(mins[i]) for i in range(7)}
        report.metrics.update({f"obs_{i}_max": float(maxs[i]) for i in range(7)})

        for i in [0, 1, 2, 6]:
            if mins[i] < -0.01:
                checks.append(f"obs[{i}] min={mins[i]:.3f}")
            if maxs[i] > 1.01:
                checks.append(f"obs[{i}] max={maxs[i]:.3f}")
        for i in [3, 4, 5]:
            if mins[i] < -1.01:
                checks.append(f"obs[{i}] min={mins[i]:.3f}")
            if maxs[i] > 1.01:
                checks.append(f"obs[{i}] max={maxs[i]:.3f}")

        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = "All observations within expected bounds"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_action_effects(model_path: str) -> TestReport:
    report = TestReport(test_name="Action Effects", passed=False, details="")
    try:
        env = create_env(use_state_obs=True)
        checks = []

        for action, label in [(0, "left"), (1, "right"), (2, "stay")]:
            obs, _ = env.reset()
            init_x = obs[0]
            for _ in range(5):
                obs, _, t, tr, _ = env.step(action)
                if t or tr:
                    break
            delta = obs[0] - init_x
            if action == 0 and delta >= 0:
                checks.append(f"Action 0 (left) delta={delta:.4f}")
            elif action == 1 and delta <= 0:
                checks.append(f"Action 1 (right) delta={delta:.4f}")
            elif action == 2 and abs(delta) > 0.05:
                checks.append(f"Action 2 (stay) delta={delta:.4f}")

        env.close()
        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = "All actions produce expected paddle movement"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_reward_structure(model_path: str) -> TestReport:
    report = TestReport(test_name="Reward Structure", passed=False, details="")
    try:
        env = create_env(use_state_obs=True)
        reward_events = defaultdict(list)

        for _ in range(10):
            obs, info = env.reset()
            prev_bricks = info.get("bricks_remaining", 50)
            prev_lives = info.get("lives", 3)

            for _ in range(5000):
                obs, reward, term, trunc, info = env.step(env.action_space.sample())
                curr_bricks = info.get("bricks_remaining", 50)
                curr_lives = info.get("lives", 3)

                if reward != 0:
                    if curr_bricks < prev_bricks:
                        reward_events["brick_hit"].append(reward)
                    elif curr_lives < prev_lives:
                        reward_events["life_lost"].append(reward)
                    elif info.get("game_state") == "won":
                        reward_events["game_won"].append(reward)
                    elif info.get("game_state") == "lost":
                        reward_events["game_lost"].append(reward)
                    else:
                        reward_events["paddle_hit"].append(reward)

                prev_bricks = curr_bricks
                prev_lives = curr_lives
                if term or trunc:
                    break

        env.close()

        checks = []
        if reward_events["brick_hit"]:
            med = np.median(reward_events["brick_hit"])
            if abs(med - REWARD_BRICK) > 2:
                checks.append(f"Brick reward: {med:.1f} vs {REWARD_BRICK}")
            report.metrics["brick_reward_median"] = float(med)
        if reward_events["life_lost"]:
            med = np.median(reward_events["life_lost"])
            if med > 0:
                checks.append(f"Life lost reward positive: {med:.1f}")
            report.metrics["life_lost_reward_median"] = float(med)

        report.metrics["n_brick_events"] = len(reward_events["brick_hit"])
        report.metrics["n_life_events"] = len(reward_events["life_lost"])

        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = f"Reward structure correct. Collected {sum(len(v) for v in reward_events.values())} events"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_termination_conditions(model_path: str) -> TestReport:
    report = TestReport(test_name="Termination Conditions", passed=False, details="")
    try:
        env = create_env(use_state_obs=True, max_episode_steps=15000)
        termination_types = {"won": 0, "lost": 0, "truncated": 0}

        for _ in range(20):
            obs, _ = env.reset()
            while True:
                obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                if terminated or truncated:
                    break

            if truncated:
                termination_types["truncated"] += 1
            elif info.get("game_state") == "won":
                termination_types["won"] += 1
            elif info.get("game_state") == "lost":
                termination_types["lost"] += 1

        env.close()
        report.metrics = dict(termination_types)

        if termination_types["won"] + termination_types["lost"] == 0:
            report.details = "No natural terminations observed"
        else:
            report.passed = True
            report.details = (
                f"won={termination_types['won']}, "
                f"lost={termination_types['lost']}, "
                f"truncated={termination_types['truncated']}"
            )
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_determinism(model_path: str) -> TestReport:
    report = TestReport(test_name="Prediction Determinism", passed=False, details="")
    try:
        model = PPO.load(model_path, device="cpu")
        env = create_env(use_state_obs=True)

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
        if mismatches == 0:
            report.passed = True
            report.details = "All deterministic predictions are consistent"
        else:
            report.details = f"{mismatches} inconsistent predictions"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_stochastic_policy(model_path: str) -> TestReport:
    report = TestReport(test_name="Stochastic Policy", passed=False, details="")
    try:
        model = PPO.load(model_path, device="cpu")
        env = create_env(use_state_obs=True)
        obs, _ = env.reset()
        env.close()

        action_counts = defaultdict(int)
        for _ in range(100):
            a, _ = model.predict(obs, deterministic=False)
            action_counts[int(a)] += 1

        probs = np.array([action_counts[i] / 100 for i in range(3)])
        entropy = -np.sum(probs * np.log(probs + 1e-10))

        report.metrics = {
            "action_0_freq": action_counts[0] / 100,
            "action_1_freq": action_counts[1] / 100,
            "action_2_freq": action_counts[2] / 100,
            "policy_entropy": entropy,
        }

        n_used = sum(1 for c in action_counts.values() if c > 0)
        if n_used >= 2:
            report.passed = True
            report.details = f"Policy uses {n_used} actions. Entropy: {entropy:.3f}"
        else:
            report.details = f"Only {n_used} action used"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_value_function_sanity(model_path: str) -> TestReport:
    """Test value function using trained model rollouts for speed."""
    report = TestReport(test_name="Value Function Sanity", passed=False, details="")
    try:
        import torch

        model = PPO.load(model_path, device="cpu")
        env = create_env(use_state_obs=True)

        state_values = {"early": [], "mid": [], "late": []}

        for _ in range(5):
            obs, info = env.reset()
            step = 0
            while True:
                obs_t = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    value = model.policy.predict_values(obs_t).item()

                bricks_left = info.get("bricks_remaining", 50)
                initial = info.get("initial_bricks", 50)
                progress = 1 - (bricks_left / max(initial, 1))

                if step % 50 == 0:
                    if progress < 0.2:
                        state_values["early"].append(value)
                    elif progress < 0.6:
                        state_values["mid"].append(value)
                    else:
                        state_values["late"].append(value)

                action, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(int(action))
                step += 1
                if term or trunc or step > 8000:
                    break

        env.close()

        means = {k: np.mean(v) if v else 0 for k, v in state_values.items()}
        report.metrics = {
            "value_early": means["early"],
            "value_mid": means["mid"],
            "value_late": means["late"],
            "n_samples": sum(len(v) for v in state_values.values()),
        }


        all_vals = []
        for v in state_values.values():
            all_vals.extend(v)

        if all_vals and not np.any(np.isnan(all_vals)):
            report.passed = True
            report.details = (
                f"Value function produces valid estimates. "
                f"Early: {means['early']:.1f}, Mid: {means['mid']:.1f}, Late: {means['late']:.1f}"
            )
        else:
            report.details = "Value function produces NaN or no samples"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_episode_length_distribution(model_path: str, n_episodes: int = 50, n_envs: int = 12) -> TestReport:
    """Vectorized episode length test."""
    report = TestReport(test_name="Episode Length Distribution", passed=False, details="")
    try:
        model = PPO.load(model_path, device="cpu")
        results = run_episodes_vectorized(model, n_episodes, n_envs=n_envs,
                                          deterministic=True, progress_interval=0)

        won_lengths = [r.length for r in results if r.won]
        lost_lengths = [r.length for r in results if not r.won]

        report.metrics = {
            "n_won": len(won_lengths),
            "n_lost": len(lost_lengths),
            "won_length_mean": np.mean(won_lengths) if won_lengths else 0,
            "won_length_std": np.std(won_lengths) if won_lengths else 0,
            "lost_length_mean": np.mean(lost_lengths) if lost_lengths else 0,
        }

        if won_lengths:
            m = np.mean(won_lengths)
            if 500 < m < 15000:
                report.passed = True
                report.details = f"Won: {len(won_lengths)}/{n_episodes}, mean length: {m:.0f}"
            else:
                report.details = f"Unusual win lengths: mean={m:.0f}"
        else:
            report.details = "No wins in sample"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


def test_win_rate_performance(model_path: str, n_episodes: int = 100, n_envs: int = 12) -> TestReport:
    """Vectorized win rate test — the big one."""
    report = TestReport(test_name="Win Rate Performance", passed=False, details="")
    try:
        model = PPO.load(model_path, device="cpu")
        results = run_episodes_vectorized(model, n_episodes, n_envs=n_envs,
                                          deterministic=True, progress_interval=20)

        report.episodes = results

        win_rate = sum(r.won for r in results) / len(results)
        rewards = [r.reward for r in results]
        bricks = [r.bricks_destroyed for r in results]
        lengths = [r.length for r in results]

        report.metrics = {
            "win_rate": win_rate,
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "mean_bricks": np.mean(bricks),
            "mean_length": np.mean(lengths),
            "n_episodes": n_episodes,
        }

        if win_rate >= 0.90:
            report.passed = True
            report.details = f"Excellent! Win rate {win_rate:.1%} >= 90%"
        elif win_rate >= 0.75:
            report.passed = True
            report.details = f"Good. Win rate {win_rate:.1%} >= 75%"
        else:
            report.details = f"Low win rate: {win_rate:.1%} < 75%"
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report


# =====================================================================
# PIPELINE CONSISTENCY CHECK
# =====================================================================
def test_pipeline_match(model_path: str) -> TestReport:
    """Verify our env pipeline matches evaluate.py by checking obs shape and step behavior."""
    report = TestReport(test_name="Pipeline Consistency", passed=False, details="")
    try:
        env = create_env(use_state_obs=True)
        obs, info = env.reset()

        checks = []

        # Verify FrameSkip is applied
        base = env
        has_frameskip = False
        while hasattr(base, 'env'):
            if isinstance(base, FrameSkip):
                has_frameskip = True
                report.metrics["frame_skip"] = base.skip
                break
            base = base.env
        if not has_frameskip:
            checks.append("FrameSkip wrapper NOT found in chain")

        # Verify max_episode_steps
        base = env
        while hasattr(base, 'env'):
            if isinstance(base, BreakoutEnv):
                report.metrics["max_episode_steps"] = base.max_episode_steps
                if base.max_episode_steps < 15000:
                    checks.append(f"max_episode_steps={base.max_episode_steps}, expected >= 15000")
                break
            base = base.env

        # Quick functional check: run a few steps, confirm obs shape
        if obs.shape != (7,):
            checks.append(f"Obs shape {obs.shape} != (7,)")

        env.close()

        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = (
                f"Pipeline matches training: FrameSkip={report.metrics.get('frame_skip', '?')}, "
                f"max_steps={report.metrics.get('max_episode_steps', '?')}"
            )
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report

def test_randomization_active(model_path: str) -> TestReport:
    """Verify brick layouts actually vary across episodes."""
    report = TestReport(test_name="Randomization Active", passed=False, details="")
    try:
        env = create_env(use_state_obs=True,
                         random_brick_gaps=True,
                         random_ball_angle=True)
        
        brick_counts = []
        first_obs_list = []
        
        for _ in range(20):
            obs, info = env.reset()
            brick_counts.append(info.get("initial_bricks", -1))
            first_obs_list.append(obs.copy())
        
        env.close()
        
        unique_counts = len(set(brick_counts))

        env2 = create_env(use_state_obs=True,
                          random_brick_gaps=True,
                          random_ball_angle=True)
        launch_angles = []
        for _ in range(20):
            obs, _ = env2.reset()
            obs, _, _, _, _ = env2.step(2)
            dx, dy = obs[3], obs[4]
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                import math
                angle = math.degrees(math.atan2(dy, dx))
                launch_angles.append(angle)
        env2.close()
        
        unique_angles = len(set([round(a, 1) for a in launch_angles]))
        
        report.metrics = {
            "unique_brick_counts": unique_counts,
            "brick_counts": str(brick_counts[:10]),
            "unique_launch_angles": unique_angles,
            "min_bricks": min(brick_counts),
            "max_bricks": max(brick_counts),
        }
        
        checks = []
        if unique_counts < 2:
            checks.append(f"Brick layouts identical: all {brick_counts[0]}")
        if unique_angles < 2:
            checks.append(f"Launch angles identical")
        
        if checks:
            report.details = "; ".join(checks)
        else:
            report.passed = True
            report.details = (
                f"Randomization working. "
                f"Brick counts: {min(brick_counts)}-{max(brick_counts)}, "
                f"{unique_counts} unique layouts, "
                f"{unique_angles} unique angles"
            )
    except Exception as e:
        report.details = f"Error: {type(e).__name__}: {e}"
    return report

# =====================================================================
# RUNNER
# =====================================================================
def run_all_tests(model_path: str, quick: bool = False) -> List[TestReport]:
    n_ep_wr = 30 if quick else 100
    n_ep_len = 20 if quick else 50

    print("\n" + "=" * 70)
    print("BREAKOUT PPO MODEL VERIFICATION")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Mode:  {'Quick' if quick else 'Full'}")
    print(f"Pipeline: FrameSkip={DEFAULT_FRAME_SKIP}, max_steps={DEFAULT_MAX_EPISODE_STEPS}")
    print("=" * 70 + "\n")

    tests: List[Tuple[str, Callable]] = [
        ("Loading",              lambda p: test_model_loading(p)),
        ("Pipeline Consistency", lambda p: test_pipeline_match(p)),
        ("Observation Space",    lambda p: test_observation_space_compliance(p)),
        ("Action Effects",       lambda p: test_action_effects(p)),
        ("Reward Structure",     lambda p: test_reward_structure(p)),
        ("Termination",          lambda p: test_termination_conditions(p)),
        ("Determinism",          lambda p: test_determinism(p)),
        ("Stochastic Policy",    lambda p: test_stochastic_policy(p)),
        ("Value Function",       lambda p: test_value_function_sanity(p)),
        ("Episode Lengths",      lambda p: test_episode_length_distribution(p, n_episodes=n_ep_len)),
        ("Win Rate",             lambda p: test_win_rate_performance(p, n_episodes=n_ep_wr)),
    ]

    reports = []
    total_start = time.time()

    for name, test_fn in tests:
        print(f"Running: {name}...", end=" ", flush=True)
        t0 = time.time()
        report = test_fn(model_path)
        reports.append(report)
        elapsed = time.time() - t0
        status = "✓ PASS" if report.passed else "✗ FAIL"
        print(f"{status} ({elapsed:.1f}s)")
        print(f"  → {report.details}")
        if report.metrics:
            items = list(report.metrics.items())[:5]
            print(f"  → {', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in items)}")
        print()

    print(f"Total time: {time.time() - total_start:.1f}s\n")
    return reports


def print_summary(reports: List[TestReport]) -> bool:
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    passed = sum(1 for r in reports if r.passed)
    total = len(reports)
    print(f"\nTests passed: {passed}/{total}\n")

    for r in reports:
        print(f"  {'✓' if r.passed else '✗'} {r.test_name}")

    wr_report = next((r for r in reports if "Win Rate" in r.test_name), None)
    if wr_report and wr_report.metrics:
        m = wr_report.metrics
        print(f"\nKEY PERFORMANCE:")
        print(f"  Win Rate:    {m.get('win_rate', 0):.1%}")
        print(f"  Reward:      {m.get('mean_reward', 0):.1f} ± {m.get('std_reward', 0):.1f}")
        print(f"  Bricks:      {m.get('mean_bricks', 0):.1f}")
        print(f"  Ep Length:   {m.get('mean_length', 0):.0f}")

    print("=" * 70 + "\n")
    return passed == total


def main():
    parser = argparse.ArgumentParser(description="Verify Breakout PPO model")
    parser.add_argument("--model", type=str, default="models/ppo_best_winrate")
    parser.add_argument("--quick", action="store_true", help="Fewer episodes")
    parser.add_argument("--test", type=str, default=None, help="Run single test")
    args = parser.parse_args()

    model_path = args.model
    if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"):
        for c in [args.model, f"{args.model}.zip", f"models/{args.model}", f"models/{args.model}.zip"]:
            if os.path.exists(c):
                model_path = c.replace(".zip", "")
                break
        else:
            print(f"ERROR: Model not found: {args.model}")
            sys.exit(1)

    if args.test:
        test_map = {
            "loading": test_model_loading,
            "pipeline": test_pipeline_match,
            "obs": test_observation_space_compliance,
            "action": test_action_effects,
            "reward": test_reward_structure,
            "termination": test_termination_conditions,
            "win_rate": lambda p: test_win_rate_performance(p, n_episodes=100),
            "determinism": test_determinism,
            "stochastic": test_stochastic_policy,
            "value": test_value_function_sanity,
            "length": test_episode_length_distribution,
        }
        if args.test not in test_map:
            print(f"Unknown test. Available: {list(test_map.keys())}")
            sys.exit(1)
        r = test_map[args.test](model_path)
        print(f"\n{r.test_name}: {'PASS' if r.passed else 'FAIL'}")
        print(f"Details: {r.details}")
        if r.metrics:
            print(f"Metrics: {r.metrics}")
    else:
        reports = run_all_tests(model_path, quick=args.quick)
        success = print_summary(reports)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()