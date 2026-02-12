from __future__ import annotations

from typing import Optional, Dict, Any, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game import (
    HeadlessGame,
    MyGame,
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    BRICK_ROWS,
    BRICK_COLUMNS,
    HAS_ARCADE,
)


STATE_DIM = 7

class BreakoutEnv(gym.Env):
    """
    Gymnasium environment for Breakout.
    
    Supports two observation modes:
    - Pixel-based (use_state_obs=False): RGB images for CNN training
    - State-based (use_state_obs=True): Normalized vector for MLP training
    
    Action Space:
        Discrete(3): 0=left, 1=right, 2=stay
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        visible: bool = False,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 10000,
        random_brick_gaps: bool = False,
        random_ball_angle: bool = False,
        speed_increase: bool = False,
        use_headless: Optional[bool] = None,
        use_state_obs: bool = False,
    ):
        super().__init__()

        self.visible = visible
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.use_state_obs = use_state_obs

        if use_headless is None:
            use_headless = not visible
        self.use_headless = use_headless

        self._game_kwargs = dict(
            max_lives=3,
            random_brick_gaps=random_brick_gaps,
            random_ball_angle=random_ball_angle,
            speed_increase=speed_increase,
        )

        if use_headless:
            self.game = HeadlessGame(**self._game_kwargs)
        else:
            if not HAS_ARCADE:
                raise RuntimeError(
                    "arcade is required for visual mode. "
                    "Install with: pip install arcade\n"
                    "Or use use_headless=True for training."
                )
            self.game = MyGame(visible=visible, **self._game_kwargs)

        self.action_space = spaces.Discrete(3)

        if self.use_state_obs:
            self.observation_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(STATE_DIM,),
                dtype=np.float32,
            )
        else:
            self.observation_space = spaces.Box(
                low=0, high=255,
                shape=(120, 160, 3), 
                dtype=np.uint8,
            )

        # Episode tracking
        self.current_step = 0
        self._episode_reward = 0.0
        self._episode_length = 0

        

    def _get_obs(self) -> np.ndarray:
        """Get observation based on mode."""
        if self.use_state_obs:
            return self.game.get_state()
        else:
            return self.game.get_image()

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self.game.reset_game(keep_score=False)
        self.current_step = 0
        self._episode_reward = 0.0
        self._episode_length = 0

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        reward, terminated = self.game.apply_action(action)
        obs = self._get_obs()

        self.current_step += 1
        self._episode_reward += reward
        self._episode_length += 1

        truncated = self.current_step >= self.max_episode_steps

        info = self._get_info()

        if terminated or truncated:
            info["episode"] = {
                "r": self._episode_reward,
                "l": self._episode_length,
                "t": self.current_step,
            }

        return obs, reward, terminated, truncated, info

    def _get_info(self) -> Dict[str, Any]:
        bricks_remaining = len(self.game.bricks)
        initial_bricks = self.game.initial_brick_count
        return {
            "score": self.game.score,
            "lives": self.game.lives,
            "game_state": self.game.game_state,
            "bricks_remaining": bricks_remaining,
            "initial_bricks": initial_bricks,
            "bricks_destroyed": initial_bricks - bricks_remaining,
            "paddle_hits": self.game.paddle_hit_count,
        }

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            if hasattr(self.game, "get_display_image"):
                return self.game.get_display_image()
            return self.game.get_image()
        return None

    def close(self) -> None:
        if hasattr(self.game, "close") and callable(self.game.close):
            self.game.close()