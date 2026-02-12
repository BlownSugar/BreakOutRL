from __future__ import annotations

import os
import sys
import time
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO, DQN

from env import BreakoutEnv
from game import SCREEN_WIDTH, SCREEN_HEIGHT

LOGS_DIR = Path(__file__).resolve().parent / "logs"
DEFAULT_EVAL_NPZ = LOGS_DIR / "evaluations.npz"

# Training pipeline defaults per algorithm
ALGO_DEFAULTS = {
    "PPO": {"frame_skip": 2, "max_episode_steps_state": 20000, "max_episode_steps_pixel": 12000},
    "DQN": {"frame_skip": 2, "max_episode_steps_state": 8000,  "max_episode_steps_pixel": 8000},
}


# ----------------------------
# Wrappers
# ----------------------------

class FrameSkip(gym.Wrapper):
    """Repeat action for N frames, accumulating reward."""
    def __init__(self, env: gym.Env, skip: int = 2):
        super().__init__(env)
        self.skip = int(skip)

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


class GrayResizeObs(gym.ObservationWrapper):
    """Convert RGB to grayscale and resize to 84x84."""
    def __init__(self, env: gym.Env, width: int = 84, height: int = 84):
        super().__init__(env)
        self.width = int(width)
        self.height = int(height)
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.height, self.width, 1), dtype=np.uint8
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return resized[..., None]


class ChannelFirstFrameStack(gym.Wrapper):
    """
    Equivalent of: GrayResizeObs -> VecTransposeImage -> VecFrameStack(4)

    Input : (84, 84, 1) uint8
    Output: (4, 84, 84) uint8
    """
    def __init__(self, env: gym.Env, n_stack: int = 4):
        super().__init__(env)
        self.n_stack = int(n_stack)

        h, w, c = env.observation_space.shape
        if c != 1:
            raise ValueError("ChannelFirstFrameStack expects grayscale obs with channel=1.")

        self.frames = np.zeros((self.n_stack, h, w), dtype=np.uint8)
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.n_stack, h, w), dtype=np.uint8
        )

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


def unwrap_to_breakout_env(env: gym.Env) -> BreakoutEnv:
    """Unwrap nested wrappers until we reach the BreakoutEnv instance."""
    cur = env
    while True:
        if isinstance(cur, BreakoutEnv):
            return cur
        if hasattr(cur, "env"):
            cur = cur.env
        else:
            raise RuntimeError("Could not unwrap to BreakoutEnv.")


# ----------------------------
# Model loading / detection
# ----------------------------

def load_sb3_model(path: str, device: str):
    """Load model, trying PPO first then DQN."""
    try:
        return PPO.load(path, device=device)
    except Exception:
        return DQN.load(path, device=device)


def detect_algorithm(model) -> str:
    """Detect whether model is PPO or DQN."""
    if isinstance(model, PPO):
        return "PPO"
    elif isinstance(model, DQN):
        return "DQN"
    return "UNKNOWN"


def infer_obs_mode(model) -> str:
    """Returns 'state' or 'pixel' based on model observation space."""
    obs_space = getattr(model, "observation_space", None)
    if obs_space is None or not hasattr(obs_space, "shape"):
        raise RuntimeError("Model has no observation_space/shape.")

    shape = obs_space.shape
    if len(shape) == 1:
        return "state"
    if len(shape) == 3:
        return "pixel"
    raise RuntimeError(f"Unknown model observation shape: {shape}")


# ----------------------------
# Environment builder
# ----------------------------

def build_env(
    *,
    mode: str,
    deterministic_env: bool,
    speed_increase: bool,
    frame_skip: int,
    max_episode_steps: int,
) -> gym.Env:
    use_random = not deterministic_env

    if mode == "state":
        base = BreakoutEnv(
            visible=False,
            max_episode_steps=max_episode_steps,
            random_brick_gaps=use_random,
            random_ball_angle=use_random,
            speed_increase=speed_increase,
            use_headless=True,
            use_state_obs=True,
        )
        env: gym.Env = FrameSkip(base, skip=frame_skip)
        return env

    base = BreakoutEnv(
        visible=False,
        max_episode_steps=max_episode_steps,
        random_brick_gaps=use_random,
        random_ball_angle=use_random,
        speed_increase=speed_increase,
        use_headless=True,
        use_state_obs=False,
    )
    env = FrameSkip(base, skip=frame_skip)
    env = GrayResizeObs(env, 84, 84)
    env = ChannelFirstFrameStack(env, n_stack=4)
    return env


def build_vec_env_for_bench(
    *,
    obs_mode: str,
    n_envs: int,
    deterministic_env: bool,
    speed_increase: bool,
    frame_skip: int,
    max_episode_steps: int,
):
    def make_one():
        def _init():
            return build_env(
                mode=obs_mode,
                deterministic_env=deterministic_env,
                speed_increase=speed_increase,
                frame_skip=frame_skip,
                max_episode_steps=max_episode_steps,
            )
        return _init
    return DummyVecEnv([make_one() for _ in range(n_envs)])


# ----------------------------
# HUD rendering
# ----------------------------

@dataclass
class SpeedPreset:
    name: str
    render_skip: int
    sleep_ms: float


SPEED_PRESETS = [
    SpeedPreset("SLOW",   render_skip=1, sleep_ms=20.0),
    SpeedPreset("NORMAL", render_skip=1, sleep_ms=6.0),
    SpeedPreset("FAST",   render_skip=2, sleep_ms=0.0),
    SpeedPreset("TURBO",  render_skip=6, sleep_ms=0.0),
]

# HUD layout constants
HUD_BAR_HEIGHT = 36
HUD_BOTTOM_HEIGHT = 28
HUD_BG_COLOR = (30, 30, 30)
HUD_TEXT_COLOR = (220, 220, 220)
HUD_ACCENT_COLOR = (100, 200, 100)
HUD_WARN_COLOR = (100, 100, 255)
HUD_DIM_COLOR = (140, 140, 140)
HUD_FONT = cv2.FONT_HERSHEY_SIMPLEX
HUD_FONT_SCALE = 0.45
HUD_FONT_THICK = 1


def draw_hud_bar(
    game_frame: np.ndarray,
    *,
    algo: str,
    obs_mode: str,
    deterministic_policy: bool,
    preset: SpeedPreset,
    episode: int,
    ep_steps: int,
    ep_reward: float,
    score: int,
    lives: int,
    bricks_remaining: int,
    initial_bricks: int,
    win_rate: float,
    win_rate_n: int,
    paused: bool,
) -> np.ndarray:
    """
    HUD Draw
    """
    h, w = game_frame.shape[:2]
    total_h = HUD_BAR_HEIGHT + h + HUD_BOTTOM_HEIGHT
    canvas = np.zeros((total_h, w, 3), dtype=np.uint8)

    # Top bar background
    canvas[:HUD_BAR_HEIGHT, :] = HUD_BG_COLOR

    # Game frame
    canvas[HUD_BAR_HEIGHT:HUD_BAR_HEIGHT + h, :] = game_frame

    # Bottom bar background
    canvas[HUD_BAR_HEIGHT + h:, :] = HUD_BG_COLOR

    # Separator lines
    canvas[HUD_BAR_HEIGHT - 1, :] = (60, 60, 60)
    canvas[HUD_BAR_HEIGHT + h, :] = (60, 60, 60)

    # --- TOP BAR: game state ---
    destroyed = initial_bricks - bricks_remaining
    progress = destroyed / max(initial_bricks, 1)

    # Left section: episode info
    left_text = f"Ep {episode}"
    cv2.putText(canvas, left_text, (8, 14),
                HUD_FONT, HUD_FONT_SCALE, HUD_ACCENT_COLOR, HUD_FONT_THICK, cv2.LINE_AA)

    # Score and lives
    score_text = f"Score: {score}  Lives: {lives}  Bricks: {destroyed}/{initial_bricks}"
    cv2.putText(canvas, score_text, (8, 30),
                HUD_FONT, HUD_FONT_SCALE, HUD_TEXT_COLOR, HUD_FONT_THICK, cv2.LINE_AA)

    # Right section: reward and win rate
    wr_color = HUD_ACCENT_COLOR if win_rate >= 0.9 else HUD_WARN_COLOR if win_rate < 0.5 else HUD_TEXT_COLOR
    right_text = f"Reward: {ep_reward:.0f}  Steps: {ep_steps}"
    text_size = cv2.getTextSize(right_text, HUD_FONT, HUD_FONT_SCALE, HUD_FONT_THICK)[0]
    cv2.putText(canvas, right_text, (w - text_size[0] - 8, 14),
                HUD_FONT, HUD_FONT_SCALE, HUD_TEXT_COLOR, HUD_FONT_THICK, cv2.LINE_AA)

    wr_text = f"WinRate({win_rate_n}): {win_rate:.0%}"
    text_size = cv2.getTextSize(wr_text, HUD_FONT, HUD_FONT_SCALE, HUD_FONT_THICK)[0]
    cv2.putText(canvas, wr_text, (w - text_size[0] - 8, 30),
                HUD_FONT, HUD_FONT_SCALE, wr_color, HUD_FONT_THICK, cv2.LINE_AA)

    # Progress bar
    bar_x1 = 340
    bar_x2 = w - 280
    bar_y = 24
    bar_h = 6
    if bar_x2 > bar_x1 + 20:
        cv2.rectangle(canvas, (bar_x1, bar_y), (bar_x2, bar_y + bar_h), (50, 50, 50), -1)
        fill_x = bar_x1 + int((bar_x2 - bar_x1) * progress)
        bar_color = (80, 200, 80) if progress < 1.0 else (80, 220, 255)
        cv2.rectangle(canvas, (bar_x1, bar_y), (fill_x, bar_y + bar_h), bar_color, -1)
        cv2.rectangle(canvas, (bar_x1, bar_y), (bar_x2, bar_y + bar_h), (80, 80, 80), 1)

    # --- BOTTOM BAR: controls and mode ---
    bottom_y = HUD_BAR_HEIGHT + h + 18

    mode_text = f"{algo} | {obs_mode.upper()}"
    if not deterministic_policy:
        mode_text += " | STOCHASTIC"
    if paused:
        mode_text += " | PAUSED"
    mode_text += f" | {preset.name}"

    cv2.putText(canvas, mode_text, (8, bottom_y),
                HUD_FONT, HUD_FONT_SCALE, HUD_DIM_COLOR, HUD_FONT_THICK, cv2.LINE_AA)

    controls = "q:quit  p:pause  m:speed  d:policy  r:reset  s:screenshot"
    text_size = cv2.getTextSize(controls, HUD_FONT, HUD_FONT_SCALE, HUD_FONT_THICK)[0]
    cv2.putText(canvas, controls, (w - text_size[0] - 8, bottom_y),
                HUD_FONT, HUD_FONT_SCALE, HUD_DIM_COLOR, HUD_FONT_THICK, cv2.LINE_AA)

    return canvas


# ----------------------------
# Evaluation file writer
# ----------------------------

def write_evaluations_npz(
    path: Path,
    *,
    timesteps: np.ndarray,
    results: np.ndarray,
    episode_lengths: np.ndarray,
    win_rates: np.ndarray,
    bricks_cleared: np.ndarray,
    backup_existing: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and backup_existing:
        ts = int(time.time())
        backup = path.parent / f"evaluations_backup_{ts}.npz"
        path.rename(backup)
        print(f"[eval] Existing {path.name} backed up to: {backup.name}")

    np.savez_compressed(
        str(path),
        timesteps=timesteps.astype(np.int64),
        results=results.astype(np.float32),
        episode_lengths=episode_lengths.astype(np.int32),
        win_rates=win_rates.astype(np.float32),
        bricks_cleared=bricks_cleared.astype(np.int32),
    )
    print(f"[eval] Wrote evaluation file: {path}")


# ----------------------------
# Benchmark runners
# ----------------------------

def run_benchmark_vec(
    model,
    vec_env,
    episodes: int,
    deterministic_policy: bool,
    log_interval: int = 10,
    rolling_window: int = 50,
) -> Dict[str, Any]:
    n_envs = vec_env.num_envs
    obs = vec_env.reset()

    ep_rewards = np.zeros(n_envs, dtype=np.float32)
    ep_lengths = np.zeros(n_envs, dtype=np.int32)

    rewards: List[float] = []
    lengths: List[int] = []
    wins: List[int] = []
    bricks_cleared_list: List[int] = []

    t0 = time.time()

    def rolling_mean(arr, w):
        if not arr:
            return 0.0
        return float(np.mean(arr[-min(w, len(arr)):]))

    while len(rewards) < episodes:
        actions, _ = model.predict(obs, deterministic=deterministic_policy)
        obs, r, dones, infos = vec_env.step(actions)

        ep_rewards += r
        ep_lengths += 1

        for i in range(n_envs):
            if not dones[i]:
                continue

            info = infos[i]
            won = (info.get("game_state") == "won") or (info.get("bricks_remaining", 1) == 0)

            initial = info.get("initial_bricks", 0)
            remaining = info.get("bricks_remaining", initial)
            cleared = int(initial - remaining) if isinstance(initial, (int, np.integer)) and isinstance(remaining, (int, np.integer)) else 0

            rewards.append(float(ep_rewards[i]))
            lengths.append(int(ep_lengths[i]))
            wins.append(int(bool(won)))
            bricks_cleared_list.append(cleared)

            ep_rewards[i] = 0.0
            ep_lengths[i] = 0

            ep_idx = len(rewards)
            if log_interval > 0 and (ep_idx == 1 or ep_idx % log_interval == 0 or ep_idx == episodes):
                elapsed = time.time() - t0
                eps_per_s = ep_idx / elapsed if elapsed > 0 else 0.0
                eta_s = (episodes - ep_idx) / eps_per_s if eps_per_s > 0 else float("inf")

                print(
                    f"[bench] {ep_idx:>4}/{episodes} | "
                    f"rollR({min(rolling_window, ep_idx)})={rolling_mean(rewards, rolling_window):>7.1f} | "
                    f"rollWR={rolling_mean(wins, rolling_window):>5.1%} | "
                    f"rollBricks={rolling_mean(bricks_cleared_list, rolling_window):>5.1f} | "
                    f"rollLen={rolling_mean(lengths, rolling_window):>6.0f} | "
                    f"{eps_per_s:>6.2f} eps/s | ETA={eta_s / 60:>5.1f}m"
                )

            if len(rewards) >= episodes:
                break

    return {
        "rewards": np.asarray(rewards, dtype=np.float32),
        "lengths": np.asarray(lengths, dtype=np.int32),
        "wins": np.asarray(wins, dtype=np.int32),
        "bricks_cleared": np.asarray(bricks_cleared_list, dtype=np.int32),
        "win_rate": float(np.mean(wins)),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_len": float(np.mean(lengths)),
        "mean_bricks": float(np.mean(bricks_cleared_list)),
        "elapsed_s": float(time.time() - t0),
    }


def run_benchmark(
    model,
    env: gym.Env,
    episodes: int,
    deterministic_policy: bool,
    log_interval: int = 10,
    rolling_window: int = 50,
) -> Dict[str, Any]:
    rewards: List[float] = []
    lengths: List[int] = []
    wins: List[int] = []
    bricks_cleared_list: List[int] = []

    obs, info = env.reset()
    ep_reward = 0.0
    ep_len = 0
    t0 = time.time()

    def _rolling(arr, w):
        if not arr:
            return 0.0
        return float(np.mean(arr[-min(w, len(arr)):]))

    while len(rewards) < episodes:
        action, _ = model.predict(obs, deterministic=deterministic_policy)
        if isinstance(action, np.ndarray):
            action = int(action.item())
        else:
            action = int(action)

        obs, r, terminated, truncated, info = env.step(action)
        ep_reward += float(r)
        ep_len += 1

        if terminated or truncated:
            won = (info.get("game_state") == "won") or (info.get("bricks_remaining", 1) == 0)
            wins.append(int(bool(won)))

            initial = info.get("initial_bricks", 0)
            remaining = info.get("bricks_remaining", initial)
            bricks_cleared_list.append(
                int(initial - remaining) if isinstance(initial, (int, np.integer)) and isinstance(remaining, (int, np.integer)) else 0
            )

            rewards.append(ep_reward)
            lengths.append(ep_len)
            ep_idx = len(rewards)

            if log_interval > 0 and (ep_idx == 1 or ep_idx % log_interval == 0 or ep_idx == episodes):
                elapsed = time.time() - t0
                eps_per_s = ep_idx / elapsed if elapsed > 0 else 0.0
                remaining_s = (episodes - ep_idx) / eps_per_s if eps_per_s > 0 else float("inf")
                print(
                    f"[bench] {ep_idx:>4}/{episodes} | "
                    f"lastR={ep_reward:>7.1f} | rollR({min(rolling_window, ep_idx)})={_rolling(rewards, rolling_window):>7.1f} | "
                    f"rollWR={_rolling(wins, rolling_window):>5.1%} | "
                    f"rollBricks={_rolling(bricks_cleared_list, rolling_window):>5.1f} | "
                    f"rollLen={_rolling(lengths, rolling_window):>6.0f} | "
                    f"{eps_per_s:>6.2f} eps/s | ETA={remaining_s / 60:>5.1f}m"
                )

            obs, info = env.reset()
            ep_reward = 0.0
            ep_len = 0

    return {
        "rewards": np.asarray(rewards, dtype=np.float32),
        "lengths": np.asarray(lengths, dtype=np.int32),
        "wins": np.asarray(wins, dtype=np.int32),
        "bricks_cleared": np.asarray(bricks_cleared_list, dtype=np.int32),
        "win_rate": float(np.mean(wins)),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_len": float(np.mean(lengths)),
        "mean_bricks": float(np.mean(bricks_cleared_list)),
        "elapsed_s": float(time.time() - t0),
    }


# ----------------------------
# Play mode
# ----------------------------

def play_loop(
    model,
    env: gym.Env,
    *,
    algo: str,
    obs_mode: str,
    deterministic_policy: bool,
    window_scale: float,
) -> None:
    breakout_env = unwrap_to_breakout_env(env)
    game = breakout_env.game

    preset_idx = 1
    render_skip = SPEED_PRESETS[preset_idx].render_skip
    sleep_ms = SPEED_PRESETS[preset_idx].sleep_ms
    paused = False

    obs, info = env.reset()
    ep = 1
    ep_reward = 0.0
    ep_steps = 0

    global_step = 0
    last_n = []
    last_n_size = 50

    window_name = f"Breakout — {algo} Agent"

    print(f"\n{'='*60}")
    print(f"PLAY MODE — {algo} | {obs_mode.upper()}")
    print(f"{'='*60}")
    print("Controls:")
    print("  q/ESC  quit        p  pause       r  restart episode")
    print("  d      toggle deterministic/stochastic policy")
    print("  m      cycle speed preset")
    print("  [/]    adjust render skip    +/-  adjust sleep")
    print("  s      screenshot")
    print(f"{'='*60}\n")

    while True:
        if not paused:
            action, _ = model.predict(obs, deterministic=deterministic_policy)
            if isinstance(action, np.ndarray):
                action = int(action.item())

            obs, r, terminated, truncated, info = env.step(action)
            ep_reward += float(r)
            ep_steps += 1
            global_step += 1
            done = bool(terminated or truncated)
        else:
            done = False

        if (global_step % render_skip == 0) or done or paused:
            frame = game.get_display_image()
            if window_scale != 1.0:
                frame = cv2.resize(frame, None, fx=window_scale, fy=window_scale,
                                   interpolation=cv2.INTER_NEAREST)

            wr_est = (sum(last_n) / len(last_n)) if last_n else 0.0
            initial = info.get("initial_bricks", 0)
            remaining = info.get("bricks_remaining", initial)

            hud_frame = draw_hud_bar(
                frame,
                algo=algo,
                obs_mode=obs_mode,
                deterministic_policy=deterministic_policy,
                preset=SPEED_PRESETS[preset_idx],
                episode=ep,
                ep_steps=ep_steps,
                ep_reward=ep_reward,
                score=info.get("score", 0),
                lives=info.get("lives", 0),
                bricks_remaining=remaining if isinstance(remaining, int) else 0,
                initial_bricks=initial if isinstance(initial, int) else 0,
                win_rate=wr_est,
                win_rate_n=len(last_n),
                paused=paused,
            )

            cv2.imshow(window_name, hud_frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            elif key == ord("p"):
                paused = not paused
            elif key == ord("r"):
                obs, info = env.reset()
                ep_reward = 0.0
                ep_steps = 0
            elif key == ord("d"):
                deterministic_policy = not deterministic_policy
                print(f"[play] deterministic_policy = {deterministic_policy}")
            elif key == ord("m"):
                preset_idx = (preset_idx + 1) % len(SPEED_PRESETS)
                render_skip = SPEED_PRESETS[preset_idx].render_skip
                sleep_ms = SPEED_PRESETS[preset_idx].sleep_ms
                print(f"[play] speed = {SPEED_PRESETS[preset_idx].name}")
            elif key == ord("["):
                render_skip = max(1, render_skip - 1)
            elif key == ord("]"):
                render_skip += 1
            elif key == ord("-"):
                sleep_ms = min(100.0, sleep_ms + 2.0)
            elif key in (ord("="), ord("+")):
                sleep_ms = max(0.0, sleep_ms - 2.0)
            elif key == ord("s"):
                fname = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(fname, frame)
                print(f"[play] saved: {fname}")

            if sleep_ms > 0 and not paused:
                time.sleep(sleep_ms / 1000.0)

        if done:
            won = (info.get("game_state") == "won") or (info.get("bricks_remaining", 1) == 0)
            last_n.append(int(bool(won)))
            if len(last_n) > last_n_size:
                last_n = last_n[-last_n_size:]

            status = "WIN " if won else "LOSE"
            wr = sum(last_n) / len(last_n)
            print(f"Ep {ep:4d} | {status} | R={ep_reward:7.1f} | Steps={ep_steps:5d} | WR({len(last_n)})={wr:.0%}")

            obs, info = env.reset()
            ep += 1
            ep_reward = 0.0
            ep_steps = 0

    env.close()
    cv2.destroyAllWindows()


# ----------------------------
# main
# ----------------------------

def main():
    if sys.platform != "win32":
        os.environ.setdefault("ARCADE_HEADLESS", "True")

    parser = argparse.ArgumentParser(
        "Breakout Agent Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=str, default="models/ppo_best_winrate")
    parser.add_argument("--mode", type=str, choices=["play", "bench"], default="play")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--deterministic-env", action="store_true",
                        help="Disable random bricks/angles")
    parser.add_argument("--stochastic-policy", action="store_true",
                        help="Sample actions stochastically")
    parser.add_argument("--no-speed-increase", action="store_true")
    parser.add_argument("--frame-skip", type=int, default=None,
                        help="Override frame skip (auto-detected from algorithm if not set)")
    parser.add_argument("--window-scale", type=float, default=1.0)
    parser.add_argument("--eval-out", type=str, default=str(DEFAULT_EVAL_NPZ))
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--rolling-window", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--n-envs", type=int, default=12)
    args = parser.parse_args()

    # --- Locate model ---
    model_path = args.model
    if not model_path.endswith(".zip") and os.path.exists(model_path + ".zip"):
        model_path = model_path + ".zip"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model: {model_path}")

    # --- Load model and detect config ---
    tmp_model = load_sb3_model(model_path, device="cpu")
    algo = detect_algorithm(tmp_model)
    obs_mode = infer_obs_mode(tmp_model)

    # Auto-select device
    if args.device == "auto":
        device = "cpu" if obs_mode == "state" else "auto"
    else:
        device = args.device

    model = load_sb3_model(model_path, device=device)

    # --- Auto-detect frame skip from algorithm ---
    if args.frame_skip is not None:
        frame_skip = args.frame_skip
    else:
        defaults = ALGO_DEFAULTS.get(algo, ALGO_DEFAULTS["PPO"])
        frame_skip = defaults["frame_skip"]

    # --- Auto-detect max episode steps ---
    defaults = ALGO_DEFAULTS.get(algo, ALGO_DEFAULTS["PPO"])
    if obs_mode == "state":
        max_episode_steps = defaults["max_episode_steps_state"]
    else:
        max_episode_steps = defaults["max_episode_steps_pixel"]

    # --- Safety check ---
    if obs_mode == "state" and algo == "DQN":
        raise RuntimeError("DQN model with STATE observations is not supported.")

    deterministic_policy = not args.stochastic_policy
    speed_increase = not args.no_speed_increase

    print(f"Algorithm:    {algo}")
    print(f"Obs mode:     {obs_mode.upper()}")
    print(f"Device:       {device}")
    print(f"Frame skip:   {frame_skip}")
    print(f"Max steps:    {max_episode_steps}")

    # --- BENCH MODE ---
    if args.mode == "bench":
        if args.episodes <= 0:
            raise ValueError("--episodes must be > 0 in bench mode.")

        n_envs = max(1, int(args.n_envs))
        print(f"\nBENCH MODE: episodes={args.episodes}, n_envs={n_envs}, "
              f"deterministic_policy={deterministic_policy}")

        env_kwargs = dict(
            obs_mode=obs_mode,
            deterministic_env=args.deterministic_env,
            speed_increase=speed_increase,
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
        )

        if n_envs == 1:
            env = build_env(mode=obs_mode, deterministic_env=args.deterministic_env,
                            speed_increase=speed_increase, frame_skip=frame_skip,
                            max_episode_steps=max_episode_steps)
            stats = run_benchmark(model, env, args.episodes, deterministic_policy,
                                  log_interval=args.log_interval, rolling_window=args.rolling_window)
            env.close()
        else:
            vec_env = build_vec_env_for_bench(n_envs=n_envs, **env_kwargs)
            stats = run_benchmark_vec(model, vec_env, args.episodes, deterministic_policy,
                                      log_interval=args.log_interval, rolling_window=args.rolling_window)
            vec_env.close()

        elapsed = stats["elapsed_s"]
        print("-" * 60)
        print(f"Algorithm:     {algo}")
        print(f"Episodes:      {args.episodes}")
        print(f"Win rate:      {stats['win_rate']:.1%}")
        print(f"Mean reward:   {stats['mean_reward']:.1f} ± {stats['std_reward']:.1f}")
        print(f"Mean bricks:   {stats['mean_bricks']:.1f}")
        print(f"Mean length:   {stats['mean_len']:.1f} steps")
        print(f"Elapsed:       {elapsed:.2f}s")
        print(f"Throughput:    {args.episodes / elapsed:.2f} eps/s")
        print("-" * 60)

        eval_out = Path(args.eval_out)
        write_evaluations_npz(
            eval_out,
            timesteps=np.asarray([0], dtype=np.int64),
            results=stats["rewards"][None, :],
            episode_lengths=stats["lengths"][None, :],
            win_rates=np.asarray([stats["win_rate"]], dtype=np.float32),
            bricks_cleared=stats["bricks_cleared"][None, :],
            backup_existing=True,
        )
        return

    # --- PLAY MODE ---
    env = build_env(
        mode=obs_mode,
        deterministic_env=args.deterministic_env,
        speed_increase=speed_increase,
        frame_skip=frame_skip,
        max_episode_steps=max_episode_steps,
    )

    play_loop(
        model,
        env,
        algo=algo,
        obs_mode=obs_mode,
        deterministic_policy=deterministic_policy,
        window_scale=float(args.window_scale),
    )


if __name__ == "__main__":
    main()