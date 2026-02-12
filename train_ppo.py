from __future__ import annotations

import os
import sys
import argparse
import time
from typing import Callable, Optional, List, Dict, Any

if sys.platform != "win32":
    os.environ.setdefault("ARCADE_HEADLESS", "True")

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecFrameStack,
    VecTransposeImage,
)

from env import BreakoutEnv


# ==========================================================================
# PREPROCESSING WRAPPERS (pixel mode only)
# ==========================================================================

class FrameSkip(gym.Wrapper):
    """Repeat action for N frames, accumulating reward."""

    def __init__(self, env: gym.Env, skip: int = 2):
        super().__init__(env)
        self.skip = skip

    def step(self, action: int):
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
    """Convert RGB to grayscale and resize to 84x84."""

    def __init__(self, env: gym.Env, width: int = 84, height: int = 84):
        super().__init__(env)
        self.width = width
        self.height = height
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(height, width, 1),
            dtype=np.uint8,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.width, self.height),
                             interpolation=cv2.INTER_AREA)
        return resized[:, :, np.newaxis]


class EpisodeStatsWrapper(gym.Wrapper):
    """Track episode statistics for logging."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._reset_stats()

    def _reset_stats(self):
        self._episode_reward = 0.0
        self._episode_length = 0
        self._bricks_cleared = 0
        self._won = False

    def reset(self, **kwargs):
        self._reset_stats()
        return self.env.reset(**kwargs)

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._episode_reward += reward
        self._episode_length += 1
        self._bricks_cleared = info.get("bricks_destroyed", 0)

        if terminated or truncated:
            self._won = (
                info.get("game_state") == "won"
                or info.get("bricks_remaining", 1) == 0
            )
            info["episode_stats"] = {
                "r": self._episode_reward,
                "l": self._episode_length,
                "bricks_cleared": self._bricks_cleared,
                "won": self._won,
            }

        return obs, reward, terminated, truncated, info


# ==========================================================================
# CALLBACKS
# ==========================================================================

class WinRateCallback(BaseCallback):
    """
    Evaluate win rate with delayed start and early stopping.
    
    Skips evaluation until training reward exceeds a threshold,
    saving time during early exploration phases.
    """

    def __init__(
        self,
        eval_env_factory: Callable[[], gym.Env],
        win_rate_target: float = 0.90,
        n_eval_episodes: int = 20,
        eval_freq: int = 200_000,
        consecutive_checks: int = 3,
        save_path: str = "models",
        verbose: int = 1,
        reward_threshold_to_start_eval: float = 200.0,
        min_steps_before_eval: int = 500_000,
    ):
        super().__init__(verbose)
        self.eval_env_factory = eval_env_factory
        self.win_rate_target = win_rate_target
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.consecutive_checks = consecutive_checks
        self.save_path = save_path
        self.reward_threshold_to_start_eval = reward_threshold_to_start_eval
        self.min_steps_before_eval = min_steps_before_eval

        self._consecutive_above = 0
        self._last_eval_step = 0
        self._best_win_rate = 0.0
        self._best_mean_reward = float("-inf")
        self._eval_env = None
        self._use_state_obs = False
        self._eval_activated = False
        self._recent_rewards: List[float] = []

    def _init_callback(self) -> None:
        os.makedirs(self.save_path, exist_ok=True)

    def _get_eval_env(self):
        if self._eval_env is None:
            self._eval_env = DummyVecEnv([self.eval_env_factory])
            if not self._use_state_obs:
                self._eval_env = VecTransposeImage(self._eval_env)
                self._eval_env = VecFrameStack(self._eval_env, n_stack=4)
        return self._eval_env

    def set_state_obs_mode(self, use_state: bool):
        """Configure for state vs pixel observation mode."""
        self._use_state_obs = use_state

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode_stats" in info:
                self._recent_rewards.append(info["episode_stats"]["r"])
                if len(self._recent_rewards) > 100:
                    self._recent_rewards = self._recent_rewards[-100:]


        if not self._eval_activated:
            if self.num_timesteps < self.min_steps_before_eval:
                return True

            if len(self._recent_rewards) < 20:
                return True

            mean_recent = np.mean(self._recent_rewards[-50:])
            if mean_recent < self.reward_threshold_to_start_eval:
                return True

            self._eval_activated = True
            self._last_eval_step = self.num_timesteps
            if self.verbose:
                print(f"\n{'='*65}")
                print(f"EVAL ACTIVATED @ {self.num_timesteps:,} steps")
                print(f"  Mean reward: {mean_recent:.1f} >= "
                      f"{self.reward_threshold_to_start_eval}")
                print(f"  Will evaluate every {self.eval_freq:,} steps")
                print(f"{'='*65}\n")
            eval_env = self._get_eval_env()
            results = self._evaluate(eval_env)
            self._log_results(results)
            return self._check_stopping(results)

        # Regular eval frequency check
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        eval_env = self._get_eval_env()
        results = self._evaluate(eval_env)
        self._log_results(results)
        return self._check_stopping(results)

    def _evaluate(self, eval_env) -> Dict[str, Any]:
        episode_rewards = []
        episode_wins = 0
        episode_bricks = []

        obs = eval_env.reset()
        current_reward = 0.0

        while len(episode_rewards) < self.n_eval_episodes:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, dones, infos = eval_env.step(action)
            current_reward += float(reward[0])

            if dones[0]:
                info = infos[0]
                won = (
                    info.get("game_state") == "won"
                    or info.get("bricks_remaining", 1) == 0
                )
                if won:
                    episode_wins += 1

                episode_rewards.append(current_reward)
                initial = info.get("initial_bricks", 50)
                remaining = info.get("bricks_remaining", 0)
                episode_bricks.append(initial - remaining)
                current_reward = 0.0

        return {
            "rewards": episode_rewards,
            "wins": episode_wins,
            "bricks": episode_bricks,
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "win_rate": episode_wins / self.n_eval_episodes,
            "mean_bricks": float(np.mean(episode_bricks)),
        }

    def _log_results(self, results: Dict[str, Any]) -> None:
        wr = results["win_rate"]
        mr = results["mean_reward"]
        sr = results["std_reward"]
        mb = results["mean_bricks"]
        wins = results["wins"]

        self.logger.record("eval/win_rate", wr)
        self.logger.record("eval/mean_reward", mr)
        self.logger.record("eval/std_reward", sr)
        self.logger.record("eval/mean_bricks_cleared", mb)

        if wr > self._best_win_rate:
            self._best_win_rate = wr
            self.model.save(os.path.join(self.save_path, "ppo_best_winrate"))
            if self.verbose:
                print(f"  -> New best win rate: {wr:.1%} (saved)")

        if mr > self._best_mean_reward:
            self._best_mean_reward = mr
            self.model.save(os.path.join(self.save_path, "ppo_best_reward"))

        if self.verbose:
            print(f"\n{'='*65}")
            print(f"EVALUATION @ {self.num_timesteps:,} steps")
            print(f"-" * 65)
            print(f"  Win rate:      {wr:.1%} ({wins}/{self.n_eval_episodes})")
            print(f"  Mean reward:   {mr:.1f} ± {sr:.1f}")
            print(f"  Mean bricks:   {mb:.1f}")
            print(f"  Best win rate: {self._best_win_rate:.1%}")
            print(f"{'='*65}\n")

    def _check_stopping(self, results: Dict[str, Any]) -> bool:
        if results["win_rate"] >= self.win_rate_target:
            self._consecutive_above += 1
            if self.verbose:
                print(f"  TARGET MET! ({self._consecutive_above}/{self.consecutive_checks})")
        else:
            self._consecutive_above = 0

        if self._consecutive_above >= self.consecutive_checks:
            if self.verbose:
                print(f"\n{'*'*65}")
                print("MASTERY ACHIEVED! Stopping training early.")
                print(f"  Final win rate: {results['win_rate']:.1%}")
                print(f"  Total steps: {self.num_timesteps:,}")
                print(f"{'*'*65}\n")
            self.model.save(os.path.join(self.save_path, "ppo_breakout_mastered"))
            return False
        return True

    def _on_training_end(self) -> None:
        if self._eval_env is not None:
            self._eval_env.close()


class TrainingMetricsCallback(BaseCallback):
    """Track training episode statistics."""

    def __init__(self, log_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self._episode_rewards: List[float] = []
        self._episode_wins: int = 0
        self._episode_count: int = 0
        self._last_log_step: int = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode_stats" in info:
                stats = info["episode_stats"]
                self._episode_rewards.append(stats["r"])
                self._episode_count += 1
                if stats.get("won", False):
                    self._episode_wins += 1

        if self.num_timesteps - self._last_log_step >= self.log_freq:
            self._last_log_step = self.num_timesteps
            if self._episode_count > 0:
                wr = self._episode_wins / self._episode_count
                self.logger.record("train/win_rate", wr)
                self.logger.record("train/episodes", self._episode_count)
                if self._episode_rewards:
                    recent = self._episode_rewards[-100:]
                    self.logger.record("train/mean_reward_100ep", np.mean(recent))

            if self._episode_count > 500:
                self._episode_rewards = self._episode_rewards[-100:]
                self._episode_wins = 0
                self._episode_count = 0

        return True


class ProgressCallback(BaseCallback):
    """Print training progress."""

    def __init__(self, total_timesteps: int, print_freq: int = 100_000):
        super().__init__(verbose=0)
        self.total_timesteps = total_timesteps
        self.print_freq = print_freq
        self._last_print = 0
        self._start_time = None

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        print(f"\nTraining started at {time.strftime('%H:%M:%S')}")
        print("-" * 50)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_print >= self.print_freq:
            self._last_print = self.num_timesteps
            elapsed = time.time() - self._start_time
            progress = self.num_timesteps / self.total_timesteps
            fps = self.num_timesteps / elapsed if elapsed > 0 else 0
            eta = (self.total_timesteps - self.num_timesteps) / fps if fps > 0 else 0
            print(
                f"Step {self.num_timesteps:>10,} / {self.total_timesteps:,} "
                f"({progress:5.1%}) | "
                f"FPS: {fps:5.0f} | "
                f"Elapsed: {elapsed / 60:5.1f}m | "
                f"ETA: {eta / 60:5.1f}m"
            )
        return True


# ==========================================================================
# ENVIRONMENT FACTORY
# ==========================================================================

def make_env_pixel(
    random_brick_gaps: bool = True,
    random_ball_angle: bool = True,
    speed_increase: bool = True,
    max_episode_steps: int = 8000,
    frame_skip: int = 2,
    env_id: int = 0,
) -> Callable[[], gym.Env]:
    """Create pixel-based environment with preprocessing."""
    def _init() -> gym.Env:
        env = BreakoutEnv(
            visible=False,
            max_episode_steps=max_episode_steps,
            random_brick_gaps=random_brick_gaps,
            random_ball_angle=random_ball_angle,
            speed_increase=speed_increase,
            use_headless=True,
            use_state_obs=False,
        )
        env = FrameSkip(env, skip=frame_skip)
        env = GrayResizeObs(env, width=84, height=84)
        env = EpisodeStatsWrapper(env)
        env = Monitor(env)
        return env
    return _init


def make_env_state(
    random_brick_gaps: bool = True,
    random_ball_angle: bool = True,
    speed_increase: bool = True,
    max_episode_steps: int = 15000,
    env_id: int = 0,
) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        env = BreakoutEnv(
            visible=False,
            max_episode_steps=max_episode_steps,
            random_brick_gaps=random_brick_gaps,
            random_ball_angle=random_ball_angle,
            speed_increase=speed_increase,
            use_headless=True,
            use_state_obs=True,
        )
        env = FrameSkip(env, skip=2)
        env = EpisodeStatsWrapper(env)
        env = Monitor(env)
        return env
    return _init


def make_vec_env(
    n_envs: int,
    use_subproc: bool = True,
    use_state_obs: bool = False,
    **env_kwargs,
):
    if use_state_obs:
        state_kwargs = {k: v for k, v in env_kwargs.items() if k != 'frame_skip'}
        env_fns = [make_env_state(env_id=i, **state_kwargs) for i in range(n_envs)]
    else:
        env_fns = [make_env_pixel(env_id=i, **env_kwargs) for i in range(n_envs)]

    if use_state_obs or not use_subproc or n_envs <= 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns)

    if not use_state_obs:
        vec_env = VecTransposeImage(vec_env)
        vec_env = VecFrameStack(vec_env, n_stack=4)

    return vec_env


# ==========================================================================
# MAIN
# ==========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train PPO agent for Breakout",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--n-envs", type=int, default=12)
    parser.add_argument("--eval-freq", type=int, default=200_000,
                        help="Eval frequency AFTER eval activation")
    parser.add_argument("--win-target", type=float, default=0.90)
    parser.add_argument("--no-randomize", action="store_true")
    parser.add_argument("--no-speed-increase", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--use-dummy-vec", action="store_true")
    parser.add_argument(
        "--state-obs", action="store_true",
        help="Use state vector observations + MLP (recommended for 90%% win rate)"
    )
    parser.add_argument(
        "--eval-reward-threshold", type=float, default=200.0,
        help="Min mean reward before starting evaluations"
    )

    args = parser.parse_args()

    use_random = not args.no_randomize
    use_speed = not args.no_speed_increase
    use_state = args.state_obs

    # =================================================================
    print(f"\n{'='*70}")
    print("BREAKOUT PPO TRAINING")
    print(f"{'='*70}")
    print(f"  Mode:               {'STATE (MLP)' if use_state else 'PIXEL (CNN)'}")
    print(f"  Total timesteps:    {args.timesteps:,}")
    print(f"  Parallel envs:      {args.n_envs}")
    print(f"  Randomized bricks:  {use_random}")
    print(f"  Random ball angle:  {use_random}")
    print(f"  Speed increase:     {use_speed}")
    print(f"  Win rate target:    {args.win_target:.0%}")
    print(f"  Eval frequency:     every {args.eval_freq:,} steps (after activation)")
    print(f"  Eval activation:    mean reward >= {args.eval_reward_threshold}")
    print(f"{'='*70}\n")

    # =================================================================
    models_dir = "models"
    logs_dir = "logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # =================================================================
    env_kwargs = dict(
        random_brick_gaps=use_random,
        random_ball_angle=use_random,
        speed_increase=use_speed,
        frame_skip=2,
    )


    print("Creating training environments...")
    train_env = make_vec_env(
        n_envs=args.n_envs,
        use_subproc=not args.use_dummy_vec,
        use_state_obs=use_state,
        **env_kwargs,
    )
    print(f"  Observation space: {train_env.observation_space}")
    print(f"  Action space: {train_env.action_space}")

    # =================================================================
    # HYPERPARAMETERS
    # =================================================================
    if use_state:
        POLICY = "MlpPolicy"
        N_STEPS = 2048
        BATCH_SIZE = 512 
        N_EPOCHS = 5
        GAMMA = 0.99
        GAE_LAMBDA = 0.95
        LEARNING_RATE = 3e-4
        CLIP_RANGE = 0.2
        ENT_COEF = 0.01
        VF_COEF = 0.5
        MAX_GRAD_NORM = 0.5
        POLICY_KWARGS = dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128])
        )
    else:
        POLICY = "CnnPolicy"
        N_STEPS = 2048
        BATCH_SIZE = 256
        N_EPOCHS = 4
        GAMMA = 0.99
        GAE_LAMBDA = 0.95
        LEARNING_RATE = 2.5e-4
        CLIP_RANGE = 0.2
        ENT_COEF = 0.005
        VF_COEF = 0.5
        MAX_GRAD_NORM = 0.5
        POLICY_KWARGS = None

    rollout_size = args.n_envs * N_STEPS

    print(f"\nPPO Configuration:")
    print(f"  policy:         {POLICY}")
    print(f"  n_steps:        {N_STEPS}")
    print(f"  batch_size:     {BATCH_SIZE}")
    print(f"  n_epochs:       {N_EPOCHS}")
    print(f"  rollout_size:   {rollout_size:,}")
    print(f"  learning_rate:  {LEARNING_RATE}")
    print(f"  clip_range:     {CLIP_RANGE}")
    print(f"  ent_coef:       {ENT_COEF}")
    if POLICY_KWARGS:
        print(f"  net_arch:       {POLICY_KWARGS['net_arch']}")

    # =================================================================
    # CREATE OR LOAD MODEL
    # =================================================================
    if use_state:
        device = "cpu"
    else:
        device = "auto"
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
                print(f"ERROR: Could not find model: {args.resume}")
                return

        print(f"\nRESUMING from: {resume_path}")
        model = PPO.load(
            resume_path,
            env=train_env,
            device=device,
            tensorboard_log=logs_dir,
        )
    else:
        print("\nCreating new PPO model...")
        model_kwargs = dict(
            policy=POLICY,
            env=train_env,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=N_EPOCHS,
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
            learning_rate=LEARNING_RATE,
            clip_range=CLIP_RANGE,
            ent_coef=ENT_COEF,
            vf_coef=VF_COEF,
            max_grad_norm=MAX_GRAD_NORM,
            verbose=1,
            tensorboard_log=logs_dir,
            device=device,
        )
        if POLICY_KWARGS:
            model_kwargs["policy_kwargs"] = POLICY_KWARGS

        model = PPO(**model_kwargs)

    print(f"  Device: {model.device}")

# =================================================================
# CALLBACKS
# =================================================================
    eval_env_kwargs = dict(env_kwargs)

    if use_state:
        eval_env_kwargs.pop("frame_skip", None)

        eval_env_factory = make_env_state(
            env_id=999,
            max_episode_steps=20000,
            **eval_env_kwargs,
        )
    else:
        eval_env_factory = make_env_pixel(
            env_id=999,
            max_episode_steps=12000,
            **eval_env_kwargs,
        )

    win_rate_cb = WinRateCallback(
        eval_env_factory=eval_env_factory,
        win_rate_target=args.win_target,
        n_eval_episodes=20,
        eval_freq=args.eval_freq,
        consecutive_checks=3,
        save_path=models_dir,
        verbose=1,
        reward_threshold_to_start_eval=args.eval_reward_threshold,
        min_steps_before_eval=300_000,
    )
    win_rate_cb.set_state_obs_mode(use_state)


    ckpt_freq = 50_000 if use_state else 25_000

    callbacks = CallbackList([
        win_rate_cb,
        CheckpointCallback(
            save_freq=max(ckpt_freq // args.n_envs, 2_000),
            save_path=models_dir,
            name_prefix="ppo_checkpoint",
            save_replay_buffer=False,
            save_vecnormalize=False,
        ),
        TrainingMetricsCallback(log_freq=10_000),
        ProgressCallback(args.timesteps, print_freq=200_000),
    ])

    # =================================================================
    # TRAINING
    # =================================================================
    print(f"\n{'='*70}")
    print("STARTING TRAINING")
    print(f"{'='*70}")
    print(f"  Target: {args.win_target:.0%} win rate for 3 consecutive evals")
    print(f"  Eval starts when: mean reward >= {args.eval_reward_threshold}")
    print(f"  Then evals every: {args.eval_freq:,} steps")
    print(f"-" * 70)

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=not bool(args.resume),
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted!")
        path = os.path.join(models_dir, "ppo_interrupted")
        model.save(path)
        print(f"Saved to: {path}.zip")
        print(f"Resume:   python train_ppo.py --resume {path} "
              f"--timesteps {args.timesteps}"
              f"{' --state-obs' if use_state else ''}")

    final_path = os.path.join(models_dir, "ppo_final")
    model.save(final_path)
    train_env.close()

    print(f"\n{'='*70}")
    print("TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"  Final model:   {final_path}.zip")
    print(f"  Best win rate: models/ppo_best_winrate.zip"
          f" ({win_rate_cb._best_win_rate:.1%})")
    print(f"  Best reward:   models/ppo_best_reward.zip"
          f" ({win_rate_cb._best_mean_reward:.1f})")
    print(f"\nTo evaluate:")
    print(f"  python evaluate.py --model models/ppo_best_winrate")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()