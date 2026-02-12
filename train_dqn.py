from __future__ import annotations

import os
import sys
import time
import argparse

if sys.platform != "win32":
    os.environ.setdefault("ARCADE_HEADLESS", "True")

from typing import Callable, List, Dict, Any

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecFrameStack,
    VecTransposeImage,
)

from env import BreakoutEnv


# =========================================================================
# PREPROCESSING WRAPPERS
# =========================================================================
class GrayResizeObs(gym.ObservationWrapper):
    """Convert RGB to grayscale and resize to 84x84."""

    def __init__(self, env: gym.Env, width: int = 84, height: int = 84):
        super().__init__(env)
        self.width = width
        self.height = height
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(self.height, self.width, 1),
            dtype=np.uint8,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.width, self.height),
                             interpolation=cv2.INTER_AREA)
        return resized[..., None]


class FrameSkip(gym.Wrapper):
    """Repeat action for N frames, accumulating reward."""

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
            obs, reward, term, trunc, info = self.env.step(action)
            total_reward += float(reward)
            terminated = terminated or bool(term)
            truncated = truncated or bool(trunc)
            if terminated or truncated:
                break

        return obs, total_reward, terminated, truncated, info


class EpisodeStatsWrapper(gym.Wrapper):
    """Track episode statistics for callbacks."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._ep_reward = 0.0
        self._ep_length = 0

    def reset(self, **kwargs):
        self._ep_reward = 0.0
        self._ep_length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._ep_reward += reward
        self._ep_length += 1

        if terminated or truncated:
            info["episode_stats"] = {
                "r": self._ep_reward,
                "l": self._ep_length,
                "won": (info.get("game_state") == "won"
                        or info.get("bricks_remaining", 1) == 0),
                "bricks_cleared": info.get("bricks_destroyed", 0),
            }
        return obs, reward, terminated, truncated, info


# =========================================================================
# CALLBACKS
# =========================================================================
class DQNEvalCallback(BaseCallback):
    """
    Evaluation with win rate tracking and early stopping.
    """

    def __init__(
        self,
        eval_env_factory: Callable[[], gym.Env],
        eval_freq: int = 25_000,
        n_eval_episodes: int = 20,
        win_rate_target: float = 0.90,
        consecutive_checks: int = 3,
        save_path: str = "models",
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env_factory = eval_env_factory
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.win_rate_target = win_rate_target
        self.consecutive_checks = consecutive_checks
        self.save_path = save_path

        self._consecutive_above = 0
        self._last_eval_step = 0
        self._best_win_rate = 0.0
        self._best_reward = float("-inf")
        self._eval_env = None

    def _init_callback(self) -> None:
        os.makedirs(self.save_path, exist_ok=True)

    def _get_eval_env(self):
        if self._eval_env is None:
            self._eval_env = DummyVecEnv([self.eval_env_factory])
            self._eval_env = VecTransposeImage(self._eval_env)
            self._eval_env = VecFrameStack(self._eval_env, n_stack=4)
        return self._eval_env

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        eval_env = self._get_eval_env()
        results = self._evaluate(eval_env)
        return self._process_results(results)

    def _evaluate(self, eval_env) -> Dict[str, Any]:
        rewards = []
        wins = 0
        bricks_list = []

        obs = eval_env.reset()
        current_reward = 0.0

        while len(rewards) < self.n_eval_episodes:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, dones, infos = eval_env.step(action)
            current_reward += float(reward[0])

            if dones[0]:
                info = infos[0]
                won = (info.get("game_state") == "won"
                       or info.get("bricks_remaining", 1) == 0)
                if won:
                    wins += 1
                rewards.append(current_reward)
                initial = info.get("initial_bricks", 50)
                remaining = info.get("bricks_remaining", 0)
                bricks_list.append(initial - remaining)
                current_reward = 0.0

        return {
            "win_rate": wins / self.n_eval_episodes,
            "wins": wins,
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "mean_bricks": float(np.mean(bricks_list)),
        }

    def _process_results(self, results: Dict[str, Any]) -> bool:
        wr = results["win_rate"]
        mr = results["mean_reward"]

        self.logger.record("eval/win_rate", wr)
        self.logger.record("eval/mean_reward", mr)
        self.logger.record("eval/mean_bricks", results["mean_bricks"])

        if wr > self._best_win_rate:
            self._best_win_rate = wr
            self.model.save(os.path.join(self.save_path, "dqn_best_winrate"))
        if mr > self._best_reward:
            self._best_reward = mr
            self.model.save(os.path.join(self.save_path, "dqn_best_reward"))

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"EVAL @ {self.num_timesteps:,} steps")
            print(f"  Win rate:    {wr:.1%} ({results['wins']}/{self.n_eval_episodes})")
            print(f"  Reward:      {mr:.1f} ± {results['std_reward']:.1f}")
            print(f"  Bricks:      {results['mean_bricks']:.1f}")
            print(f"  Best WR:     {self._best_win_rate:.1%}")
            eps = getattr(self.model, 'exploration_rate', 0)
            print(f"  Epsilon:     {eps:.4f}")
            print(f"{'='*60}\n")

        if wr >= self.win_rate_target:
            self._consecutive_above += 1
            if self._consecutive_above >= self.consecutive_checks:
                if self.verbose:
                    print(f"\n{'*'*60}")
                    print(f"MASTERY! Win rate {wr:.1%} for "
                          f"{self._consecutive_above} consecutive evals")
                    print(f"{'*'*60}\n")
                self.model.save(
                    os.path.join(self.save_path, "dqn_breakout_mastered"))
                return False
        else:
            self._consecutive_above = 0

        return True

    def _on_training_end(self) -> None:
        if self._eval_env is not None:
            self._eval_env.close()


class TrainingProgressCallback(BaseCallback):
    """Print training progress with episode stats."""

    def __init__(self, print_freq: int = 50_000, verbose: int = 0):
        super().__init__(verbose)
        self.print_freq = print_freq
        self._last_print = 0
        self._start_time = None
        self._episode_rewards: List[float] = []
        self._episode_wins = 0
        self._episode_count = 0

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        print(f"\nTraining started at {time.strftime('%H:%M:%S')}")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode_stats" in info:
                stats = info["episode_stats"]
                self._episode_rewards.append(stats["r"])
                self._episode_count += 1
                if stats.get("won", False):
                    self._episode_wins += 1

        if self.num_timesteps - self._last_print >= self.print_freq:
            self._last_print = self.num_timesteps
            elapsed = time.time() - self._start_time
            fps = self.num_timesteps / elapsed if elapsed > 0 else 0

            eps = getattr(self.model, 'exploration_rate', 0)

            parts = [
                f"Step {self.num_timesteps:>9,}",
                f"FPS={fps:.0f}",
                f"eps={eps:.3f}",
            ]

            if self._episode_rewards:
                recent = self._episode_rewards[-100:]
                parts.append(f"R(100)={np.mean(recent):.1f}")

                if self._episode_count > 0:
                    wr = self._episode_wins / self._episode_count
                    parts.append(f"trainWR={wr:.1%}")

            parts.append(f"elapsed={elapsed/60:.1f}m")
            print(" | ".join(parts))

            # Reset counters periodically
            if self._episode_count > 500:
                self._episode_rewards = self._episode_rewards[-100:]
                self._episode_wins = 0
                self._episode_count = 0

        return True


# =========================================================================
# ENVIRONMENT FACTORY
# =========================================================================
def make_env(
    max_episode_steps: int = 8000,
    frame_skip: int = 2,
    env_id: int = 0,
) -> Callable[[], gym.Env]:
    """Create static (non-randomized) pixel env for DQN training."""

    def _init() -> gym.Env:
        base_env = BreakoutEnv(
            visible=False,
            max_episode_steps=max_episode_steps,
            random_brick_gaps=False,
            random_ball_angle=False,
            speed_increase=True,
            use_headless=True,
            use_state_obs=False,
        )
        env: gym.Env = FrameSkip(base_env, skip=frame_skip)
        env = GrayResizeObs(env, width=84, height=84)
        env = EpisodeStatsWrapper(env)
        env = Monitor(env)
        return env

    return _init


# =========================================================================
# MAIN
# =========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DQN Breakout Agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--win-target", type=float, default=0.90)
    parser.add_argument("--frame-skip", type=int, default=2,
                        help="Frame skip (2 matches PPO for fair comparison)")
    args = parser.parse_args()

    N_ENVS = args.n_envs
    FRAME_SKIP = args.frame_skip
    MAX_EP_STEPS = 8000

    print("=" * 70)
    print("BREAKOUT DQN TRAINING")
    print("=" * 70)
    print(f"  Timesteps:     {args.timesteps:,}")
    print(f"  Parallel envs: {N_ENVS}")
    print(f"  Frame skip:    {FRAME_SKIP}")
    print(f"  Max ep steps:  {MAX_EP_STEPS}")
    print(f"  Randomization: OFF (static layout)")
    print(f"  Win target:    {args.win_target:.0%}")
    print()

    models_dir = "models"
    logs_dir = "logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # Create environments
    train_env_fns = [
        make_env(max_episode_steps=MAX_EP_STEPS, frame_skip=FRAME_SKIP, env_id=i)
        for i in range(N_ENVS)
    ]
    train_env = DummyVecEnv(train_env_fns)
    train_env = VecTransposeImage(train_env)
    train_env = VecFrameStack(train_env, n_stack=4)

    obs_shape = train_env.observation_space.shape
    print(f"  Obs shape:     {obs_shape}")

    BUFFER_SIZE = 50_000

    buffer_mb = BUFFER_SIZE * 2 * np.prod(obs_shape) / (1024**2)
    print(f"  Buffer size:   {BUFFER_SIZE:,} (~{buffer_mb:.0f} MB)")

    # Hyperparameters
    LEARNING_RATE = 1e-4
    GAMMA = 0.99
    BATCH_SIZE = 64
    LEARNING_STARTS = 10_000
    TRAIN_FREQ = 4
    GRADIENT_STEPS = 1
    TARGET_UPDATE = 5_000
    EXPLORATION_FRACTION = 0.3
    EXPLORATION_INITIAL = 1.0
    EXPLORATION_FINAL = 0.02

    print(f"\n  DQN Hyperparameters:")
    print(f"    learning_rate:     {LEARNING_RATE}")
    print(f"    gamma:             {GAMMA}")
    print(f"    batch_size:        {BATCH_SIZE}")
    print(f"    learning_starts:   {LEARNING_STARTS:,}")
    print(f"    train_freq:        {TRAIN_FREQ}")
    print(f"    gradient_steps:    {GRADIENT_STEPS}")
    print(f"    target_update:     {TARGET_UPDATE:,}")
    print(f"    exploration:       {EXPLORATION_INITIAL} → {EXPLORATION_FINAL} "
          f"over {EXPLORATION_FRACTION:.0%} of training")
    print()

    # Create or load model
    if args.resume:
        resume_path = args.resume
        if not resume_path.endswith(".zip"):
            resume_path += ".zip"
        if not os.path.exists(resume_path):
            candidates = [
                args.resume, f"{args.resume}.zip",
                f"models/{args.resume}", f"models/{args.resume}.zip",
            ]
            resume_path = None
            for c in candidates:
                if os.path.exists(c):
                    resume_path = c
                    break
            if resume_path is None:
                print(f"Model not found: {args.resume}")
                return

        print(f"RESUMING from: {resume_path}")
        model = DQN.load(
            resume_path,
            env=train_env,
            device="auto",
            tensorboard_log=logs_dir,
            buffer_size=BUFFER_SIZE,
        )
        # Exploration bump for resume
        model.exploration_initial_eps = 0.15
        model.exploration_final_eps = EXPLORATION_FINAL
        model.exploration_fraction = 0.2
        model.exploration_rate = 0.15
    else:
        print("Creating new DQN model...")
        model = DQN(
            policy="CnnPolicy",
            env=train_env,
            learning_rate=LEARNING_RATE,
            gamma=GAMMA,
            buffer_size=BUFFER_SIZE,
            learning_starts=LEARNING_STARTS,
            batch_size=BATCH_SIZE,
            train_freq=TRAIN_FREQ,
            gradient_steps=GRADIENT_STEPS,
            target_update_interval=TARGET_UPDATE,
            exploration_fraction=EXPLORATION_FRACTION,
            exploration_initial_eps=EXPLORATION_INITIAL,
            exploration_final_eps=EXPLORATION_FINAL,
            max_grad_norm=10.0,
            device="auto",
            verbose=1,
            tensorboard_log=logs_dir,
        )

    print(f"  Device: {model.device}")
    print()

    # Callbacks
    eval_env_factory = make_env(
        max_episode_steps=MAX_EP_STEPS,
        frame_skip=FRAME_SKIP,
        env_id=999,
    )

    eval_callback = DQNEvalCallback(
        eval_env_factory=eval_env_factory,
        eval_freq=args.eval_freq,
        n_eval_episodes=20,
        win_rate_target=args.win_target,
        consecutive_checks=3,
        save_path=models_dir,
        verbose=1,
    )

    ckpt_callback = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 5_000),
        save_path=models_dir,
        name_prefix="dqn_checkpoint",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    progress_callback = TrainingProgressCallback(
        print_freq=50_000,
        verbose=0,
    )

    callbacks = CallbackList([
        eval_callback,
        ckpt_callback,
        progress_callback,
    ])

    print("=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    print(f"  Target: {args.win_target:.0%} win rate for 3 consecutive evals")
    print(f"  Evals every {args.eval_freq:,} steps")
    print("-" * 70)

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=10,
            progress_bar=True,
            reset_num_timesteps=not bool(args.resume),
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted! Saving...")
        path = os.path.join(models_dir, "dqn_interrupted")
        model.save(path)
        print(f"Saved: {path}.zip")
        print(f"Resume: python train_dqn.py --resume {path} "
              f"--timesteps {args.timesteps}")

    final_path = os.path.join(models_dir, "dqn_final")
    model.save(final_path)
    train_env.close()

    print(f"\n{'='*70}")
    print("TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"  Final:        {final_path}.zip")
    print(f"  Best WR:      models/dqn_best_winrate.zip "
          f"({eval_callback._best_win_rate:.1%})")
    print(f"  Best reward:  models/dqn_best_reward.zip "
          f"({eval_callback._best_reward:.1f})")
    print(f"\nEvaluate:")
    print(f"  python evaluate.py --mode bench --model models/dqn_best_winrate "
          f"--deterministic-env --episodes 200")
    print(f"  python verify_dqn.py --model models/dqn_best_winrate")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()