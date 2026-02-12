from __future__ import annotations

import random
import math
from typing import Tuple, Optional, List, Set

import cv2
import numpy as np

try:
    import arcade
    HAS_ARCADE = True
except ImportError:
    HAS_ARCADE = False


# ==========================================================================
# GAME CONSTANTS
# ==========================================================================
SCREEN_WIDTH = 1024
SCREEN_HEIGHT = 576
SCREEN_TITLE = "BreakOut"

PADDLE_WIDTH = 162.6     
PADDLE_HEIGHT = 35.6
PADDLE_SPEED = 10.0
PADDLE_Y = 50.0

BALL_SIZE = 16.0
BALL_VISUAL_RADIUS_RL = 25 
BASE_BALL_SPEED = 5.0

BRICK_WIDTH = 81.3     
BRICK_HEIGHT = 35.6
BRICK_SPACING = 10
BRICK_ROWS = 5
BRICK_COLUMNS = 10
BRICK_TOP_OFFSET = 50

# Reward constants
REWARD_BRICK = 10.0
REWARD_PADDLE_HIT = 1.0
REWARD_LIFE_LOST = -5.0
REWARD_GAME_LOST = -5.0
REWARD_GAME_WON = 100.0


# ==========================================================================
# SIMPLE RECTANGLE COLLISION HELPER
# ==========================================================================
class Rect:
    """Simple rectangle for headless physics. Uses CENTER coordinates."""
    __slots__ = ("cx", "cy", "w", "h", "dx", "dy", "alive")

    def __init__(self, cx: float, cy: float, w: float, h: float):
        """
        Initialize rectangle with CENTER position and dimensions.
        
        Args:
            cx: Center X coordinate
            cy: Center Y coordinate  
            w: Width
            h: Height
        """
        self.cx = cx
        self.cy = cy
        self.w = w
        self.h = h
        self.dx = 0.0
        self.dy = 0.0
        self.alive = True

    @property
    def left(self) -> float:
        return self.cx - self.w / 2

    @property
    def right(self) -> float:
        return self.cx + self.w / 2

    @property
    def top(self) -> float:
        return self.cy + self.h / 2

    @property
    def bottom(self) -> float:
        return self.cy - self.h / 2

    def collides_with(self, other: "Rect") -> bool:
        """Check AABB collision with another rectangle."""
        return (
            self.left < other.right
            and self.right > other.left
            and self.bottom < other.top
            and self.top > other.bottom
        )


# ==========================================================================
# SPRITE CACHE — loads actual images once for display rendering
# ==========================================================================
class _SpriteCache:
    """Loads and caches sprite images as numpy arrays for display rendering."""

    _instance: Optional["_SpriteCache"] = None

    def __init__(self):
        self.background: Optional[np.ndarray] = None
        self.paddle: Optional[np.ndarray] = None
        self.ball: Optional[np.ndarray] = None
        self.brick: Optional[np.ndarray] = None
        self._loaded = False

    @classmethod
    def get(cls) -> "_SpriteCache":
        if cls._instance is None:
            cls._instance = _SpriteCache()
        return cls._instance

    def load(self) -> bool:
        """Load all sprite images. Returns True if successful."""
        if self._loaded:
            return True

        try:
            bg = cv2.imread("images/background.png")
            if bg is not None:
                self.background = cv2.resize(bg, (SCREEN_WIDTH, SCREEN_HEIGHT))
            else:
                self.background = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
                self.background[:] = (30, 20, 40)

            self.paddle = self._load_sprite("images/paddle.png", scale=0.2)
            self.ball = self._load_sprite("images/ball.png", scale=0.05)
            self.brick = self._load_sprite("images/brick.png", scale=0.1)

            self._loaded = True
            return True

        except Exception as e:
            print(f"Warning: Could not load sprites: {e}")
            self._loaded = False
            return False

    def _load_sprite(self, path: str, scale: float) -> Optional[np.ndarray]:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        h, w = img.shape[:2]
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return img


def _blit_sprite(canvas: np.ndarray, sprite: np.ndarray, cx: int, cy: int) -> None:
    """Blit a sprite onto canvas at center position (screen coordinates)."""
    sh, sw = sprite.shape[:2]
    ch, cw = canvas.shape[:2]

    x1 = cx - sw // 2
    y1 = cy - sh // 2
    x2 = x1 + sw
    y2 = y1 + sh

    src_x1 = max(0, -x1)
    src_y1 = max(0, -y1)
    src_x2 = sw - max(0, x2 - cw)
    src_y2 = sh - max(0, y2 - ch)

    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(cw, x2)
    dst_y2 = min(ch, y2)

    if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
        return
    if src_x2 <= src_x1 or src_y2 <= src_y1:
        return

    src_region = sprite[src_y1:src_y2, src_x1:src_x2]
    dst_region = canvas[dst_y1:dst_y2, dst_x1:dst_x2]

    if sprite.shape[2] == 4:
        alpha = src_region[:, :, 3:4].astype(np.float32) / 255.0
        color = src_region[:, :, :3]
        blended = (color.astype(np.float32) * alpha +
                   dst_region.astype(np.float32) * (1.0 - alpha))
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = blended.astype(np.uint8)
    else:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = src_region


def _game_to_screen_y(game_y: float) -> int:
    """Convert game Y coordinate (origin at bottom) to screen Y (origin at top)."""
    return SCREEN_HEIGHT - int(game_y)


# ==========================================================================
# HEADLESS GAME ENGINE
# ==========================================================================
class HeadlessGame:
    """
    Pure-Python Breakout game with no OpenGL dependency.
    """

    def __init__(
        self,
        *,
        max_lives: int = 3,
        random_brick_gaps: bool = False,
        random_ball_angle: bool = False,
        speed_increase: bool = False,
    ):
        self.max_lives = max_lives
        self.random_brick_gaps = random_brick_gaps
        self.random_ball_angle = random_ball_angle
        self.speed_increase = speed_increase

        # Game objects
        self.paddle: Optional[Rect] = None
        self.ball: Optional[Rect] = None
        self.bricks: List[Rect] = []

        # Game state
        self.score: int = 0
        self.lives: int = max_lives
        self.game_state: str = "serve"

        # Tracking for rewards
        self.last_score: int = 0
        self.last_lives: int = max_lives
        self.last_paddle_hits: int = 0
        self.paddle_hit_count: int = 0
        
        # Statistics
        self.initial_brick_count: int = 0
        self._bricks_destroyed: int = 0
        self._serve_count: int = 0

        # Rendering cache
        self._image_dirty: bool = True
        self._cached_image: Optional[np.ndarray] = None
        self._display_dirty: bool = True
        self._cached_display: Optional[np.ndarray] = None

        self.setup(reset_bricks=True, reset_lives=True, reset_score=True)

    def setup(
        self,
        *,
        reset_bricks: bool = True,
        reset_lives: bool = True,
        reset_score: bool = False,
    ) -> None:
        """Initialize or reset game state."""
        
        if reset_score:
            self.score = 0

        if reset_lives:
            self.lives = self.max_lives
            self.last_lives = self.max_lives

        if reset_bricks:
            self.bricks = []
            self._bricks_destroyed = 0

        # Create paddle at center bottom
        self.paddle = Rect(
            SCREEN_WIDTH / 2,
            PADDLE_Y,
            PADDLE_WIDTH,
            PADDLE_HEIGHT
        )
        self.paddle.dx = 0.0

        # Create ball on paddle
        self.ball = Rect(
            self.paddle.cx,
            self.paddle.top + BALL_SIZE / 2 + 5,
            BALL_SIZE,
            BALL_SIZE
        )
        self.ball.dx = 0.0
        self.ball.dy = 0.0

        # Reset tracking
        self.paddle_hit_count = 0
        self.last_paddle_hits = 0

        # Create bricks
        if reset_bricks:
            self._create_bricks()

        self.last_score = self.score
        self.game_state = "serve"
        self._mark_dirty()

    def _create_bricks(self) -> None:
        """Create the brick layout."""
        total_bricks_width = (
            BRICK_COLUMNS * BRICK_WIDTH
            + (BRICK_COLUMNS - 1) * BRICK_SPACING
        )
        offset_x = (SCREEN_WIDTH - total_bricks_width) / 2 + BRICK_WIDTH / 2

        for row in range(BRICK_ROWS):
            # Random gaps for curriculum learning
            skip_cols: Set[int] = set()
            if self.random_brick_gaps:
                n_skip = random.randint(0, 3)
                skip_cols = set(random.sample(range(BRICK_COLUMNS), n_skip))

            for column in range(BRICK_COLUMNS):
                if column in skip_cols:
                    continue
                    
                # FIX: Proper center coordinates
                brick_cx = offset_x + column * (BRICK_WIDTH + BRICK_SPACING)
                brick_cy = SCREEN_HEIGHT - BRICK_TOP_OFFSET - row * (BRICK_HEIGHT + BRICK_SPACING)
                
                brick = Rect(brick_cx, brick_cy, BRICK_WIDTH, BRICK_HEIGHT)
                self.bricks.append(brick)

        self.initial_brick_count = len(self.bricks)

    def _mark_dirty(self) -> None:
        """Mark both render caches as needing update."""
        self._image_dirty = True
        self._display_dirty = True
        self._cached_image = None
        self._cached_display = None

    def _get_ball_speed_multiplier(self) -> float:
        """Get speed multiplier based on progress (bricks destroyed)."""
        if not self.speed_increase or self.initial_brick_count == 0:
            return 1.0
        progress = self._bricks_destroyed / self.initial_brick_count
        # Gradual increase: up to 25% faster at completion
        return 1.0 + 0.25 * progress

    def _advance_state(self, delta_time: float) -> None:
        """Advance game physics by one step."""
        if not (self.paddle and self.ball):
            return

        # === PADDLE MOVEMENT ===
        self.paddle.cx += self.paddle.dx
        
        # Clamp paddle to screen bounds
        half_pw = self.paddle.w / 2
        if self.paddle.cx - half_pw < 0:
            self.paddle.cx = half_pw
        elif self.paddle.cx + half_pw > SCREEN_WIDTH:
            self.paddle.cx = SCREEN_WIDTH - half_pw

        # If serving, ball follows paddle
        if self.game_state == "serve":
            self._position_ball_on_paddle()
            return

        if self.game_state != "running":
            return

        # === BALL MOVEMENT ===
        speed_mult = self._get_ball_speed_multiplier()
        self.ball.cx += self.ball.dx * speed_mult
        self.ball.cy += self.ball.dy * speed_mult

        half_bs = self.ball.w / 2

        # === WALL COLLISIONS ===
        # Left wall
        if self.ball.cx - half_bs < 0:
            self.ball.cx = half_bs
            self.ball.dx = abs(self.ball.dx)
        # Right wall
        elif self.ball.cx + half_bs > SCREEN_WIDTH:
            self.ball.cx = SCREEN_WIDTH - half_bs
            self.ball.dx = -abs(self.ball.dx)

        # Top wall
        if self.ball.cy + half_bs > SCREEN_HEIGHT:
            self.ball.cy = SCREEN_HEIGHT - half_bs
            self.ball.dy = -abs(self.ball.dy)

        # Bottom - lose life
        if self.ball.cy - half_bs < 0:
            self._lose_life()
            return

        # === PADDLE COLLISION ===
        if self.ball.collides_with(self.paddle) and self.ball.dy < 0:
            self._handle_paddle_hit()

        # === BRICK COLLISIONS ===
        self._handle_brick_collisions()

        self._mark_dirty()

        # Check win condition
        if len(self.bricks) == 0:
            self.game_state = "won"

    def _handle_paddle_hit(self) -> None:
        """Handle ball-paddle collision with angle-based reflection."""
        if not (self.ball and self.paddle):
            return
            
        half_bs = self.ball.w / 2
        
        self.ball.cy = self.paddle.top + half_bs + 1

        offset = (self.ball.cx - self.paddle.cx) / (self.paddle.w / 2)
        offset = max(-0.9, min(0.9, offset)) 

        angle = math.radians(90 - offset * 45)

        speed = BASE_BALL_SPEED
        self.ball.dx = speed * math.cos(angle)
        self.ball.dy = abs(speed * math.sin(angle))

        self.paddle_hit_count += 1

    def _handle_brick_collisions(self) -> None:
        """Handle ball-brick collisions with proper reflection."""
        if not self.ball:
            return
            
        half_bs = self.ball.w / 2

        hit_brick: Optional[Rect] = None
        for brick in self.bricks:
            if not brick.alive:
                continue
            if self.ball.collides_with(brick):
                hit_brick = brick
                break

        if hit_brick is None:
            return

        overlap_left = self.ball.right - hit_brick.left
        overlap_right = hit_brick.right - self.ball.left
        overlap_bottom = self.ball.top - hit_brick.bottom
        overlap_top = hit_brick.top - self.ball.bottom

        min_x_overlap = min(overlap_left, overlap_right)
        min_y_overlap = min(overlap_bottom, overlap_top)

        if min_x_overlap < min_y_overlap:

            self.ball.dx *= -1
            if overlap_left < overlap_right:
                self.ball.cx = hit_brick.left - half_bs - 1
            else:
                self.ball.cx = hit_brick.right + half_bs + 1
        else:

            self.ball.dy *= -1
            if overlap_bottom < overlap_top:
                self.ball.cy = hit_brick.bottom - half_bs - 1
            else:
                self.ball.cy = hit_brick.top + half_bs + 1


        hit_brick.alive = False
        self.score += 10
        self._bricks_destroyed += 1


        self.bricks = [b for b in self.bricks if b.alive]

    def _position_ball_on_paddle(self) -> None:
        """Position ball on top of paddle (for serve state)."""
        if not (self.paddle and self.ball):
            return
        self.ball.cx = self.paddle.cx
        self.ball.cy = self.paddle.top + self.ball.h / 2 + 5
        self.ball.dx = 0
        self.ball.dy = 0
        self._mark_dirty()

    def _launch_ball(self) -> None:
        """Launch ball from paddle."""
        if not self.ball:
            return

        self._serve_count += 1
        speed = BASE_BALL_SPEED

        if self.random_ball_angle:

            angle_deg = random.uniform(60, 80)
            angle_rad = math.radians(angle_deg)
            self.ball.dy = speed * math.sin(angle_rad)
            direction = random.choice([-1, 1])
            self.ball.dx = direction * speed * math.cos(angle_rad)
        else:

            angle_rad = math.radians(63)
            self.ball.dy = speed * math.sin(angle_rad)

            direction = 1 if (self._serve_count % 2 == 0) else -1
            self.ball.dx = direction * speed * math.cos(angle_rad)

        self.game_state = "running"

    def _lose_life(self) -> None:
        """Handle losing a life."""
        self.lives -= 1
        self._mark_dirty()

        if self.lives <= 0:
            self.game_state = "lost"
            return

        if self.paddle:
            self.paddle.cx = SCREEN_WIDTH / 2
            self.paddle.dx = 0
        self.game_state = "serve"
        self._position_ball_on_paddle()

    def reset_game(self, keep_score: bool = True) -> None:
        """Reset game for new episode."""
        self.setup(
            reset_bricks=True,
            reset_lives=True,
            reset_score=not keep_score,
        )

    def apply_action(self, action: int) -> Tuple[float, bool]:
        """
        Apply action and advance game state.
        
        Args:
            action: 0=left, 1=right, 2=stay
            
        Returns:
            (reward, done) tuple
        """
        if not self.paddle:
            return 0.0, True

        if action == 0:
            self.paddle.dx = -PADDLE_SPEED
        elif action == 1:
            self.paddle.dx = PADDLE_SPEED
        elif action == 2:
            self.paddle.dx = 0

        if self.game_state == "serve":
            self._launch_ball()

        self._advance_state(delta_time=1 / 60.0)

        reward = self.calculate_reward()
        done = self.game_state in ("won", "lost")
        return reward, done

    def calculate_reward(self) -> float:
        """
        Calculate reward for current step.

        """
        reward = 0.0

        if not (self.paddle and self.ball):
            return reward

        # === BRICK REWARDS (primary learning signal) ===
        delta_score = self.score - self.last_score
        self.last_score = self.score
        bricks_hit = delta_score // 10

        if bricks_hit > 0:
            reward += bricks_hit * REWARD_BRICK

        # === PADDLE HIT REWARD (survival signal) ===
        paddle_hits_this_step = self.paddle_hit_count - self.last_paddle_hits
        self.last_paddle_hits = self.paddle_hit_count
        
        if paddle_hits_this_step > 0:
            reward += paddle_hits_this_step * REWARD_PADDLE_HIT

        # === LIFE LOSS PENALTY ===
        lives_lost = self.last_lives - self.lives
        if lives_lost > 0:
            reward += lives_lost * REWARD_LIFE_LOST
        self.last_lives = self.lives

        # === TERMINAL REWARDS ===
        if self.game_state == "lost":
            reward += REWARD_GAME_LOST
        elif self.game_state == "won":
            reward += REWARD_GAME_WON

        return reward

    def get_image(self) -> np.ndarray:
        """
        Render at low resolution for RL observations.

        """
        if not self._image_dirty and self._cached_image is not None:
            return self._cached_image

        RW, RH = 160, 120
        sx = RW / SCREEN_WIDTH    # 0.156
        sy = RH / SCREEN_HEIGHT   # 0.208

        frame = np.zeros((RH, RW, 3), dtype=np.uint8)

        # Bricks — solid bright color
        for brick in self.bricks:
            if not brick.alive:
                continue
            x1 = max(0, int(brick.left * sx))
            x2 = min(RW, int(brick.right * sx))
            y1 = max(0, int((SCREEN_HEIGHT - brick.top) * sy))
            y2 = min(RH, int((SCREEN_HEIGHT - brick.bottom) * sy))
            if x2 > x1 and y2 > y1:
                frame[y1:y2, x1:x2] = (80, 160, 240)

        # Paddle — bright white
        if self.paddle:
            x1 = max(0, int(self.paddle.left * sx))
            x2 = min(RW, int(self.paddle.right * sx))
            y1 = max(0, int((SCREEN_HEIGHT - self.paddle.top) * sy))
            y2 = min(RH, int((SCREEN_HEIGHT - self.paddle.bottom) * sy))
            if x2 > x1 and y2 > y1:
                frame[y1:y2, x1:x2] = (220, 220, 220)

        # Ball — draw at 4px radius minimum for visibility
        if self.ball:
            bcx = int(self.ball.cx * sx)
            bcy = int((SCREEN_HEIGHT - self.ball.cy) * sy)
            radius = max(4, int(self.ball.w / 2 * sx) + 2)
            y1 = max(0, bcy - radius)
            y2 = min(RH, bcy + radius)
            x1 = max(0, bcx - radius)
            x2 = min(RW, bcx + radius)
            if x2 > x1 and y2 > y1:
                frame[y1:y2, x1:x2] = (255, 255, 150)

        self._cached_image = frame
        self._image_dirty = False
        return frame

    def get_display_image(self) -> np.ndarray:
        """
        sprite-based rendering.
        """
        if not self._display_dirty and self._cached_display is not None:
            return self._cached_display

        cache = _SpriteCache.get()
        has_sprites = cache.load()

        # Fallback to simple rendering if sprites unavailable
        if not has_sprites:
            rgb = self.get_image()
            self._cached_display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self._display_dirty = False
            return self._cached_display

        # Start with background
        frame = cache.background.copy()

        # Draw bricks
        if cache.brick is not None:
            for brick in self.bricks:
                if not brick.alive:
                    continue
                scr_x = int(brick.cx)
                scr_y = _game_to_screen_y(brick.cy)
                _blit_sprite(frame, cache.brick, scr_x, scr_y)

        # Draw paddle
        if self.paddle and cache.paddle is not None:
            scr_x = int(self.paddle.cx)
            scr_y = _game_to_screen_y(self.paddle.cy)
            _blit_sprite(frame, cache.paddle, scr_x, scr_y)

        # Draw ball
        if self.ball and cache.ball is not None:
            scr_x = int(self.ball.cx)
            scr_y = _game_to_screen_y(self.ball.cy)
            _blit_sprite(frame, cache.ball, scr_x, scr_y)

        # Draw UI text
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, f"Score: {self.score}", (10, 30),
                    font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Lives: {self.lives}", (SCREEN_WIDTH - 150, 30),
                    font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw state messages
        if self.game_state == "serve":
            cv2.putText(frame, "Press SPACE to serve",
                        (SCREEN_WIDTH // 2 - 150, SCREEN_HEIGHT // 2),
                        font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        elif self.game_state == "won":
            cv2.putText(frame, "YOU WIN!",
                        (SCREEN_WIDTH // 2 - 80, SCREEN_HEIGHT // 2),
                        font, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
        elif self.game_state == "lost":
            cv2.putText(frame, "GAME OVER",
                        (SCREEN_WIDTH // 2 - 100, SCREEN_HEIGHT // 2),
                        font, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

        self._cached_display = frame
        self._display_dirty = False
        return frame

    def get_state(self) -> np.ndarray:
        """
        Return normalized state vector for RL training.
        
        Vector layout (7 floats):
          [0]  paddle_x          normalized to [0, 1]
          [1]  ball_x            normalized to [0, 1]
          [2]  ball_y            normalized to [0, 1]
          [3]  ball_dx           normalized to [-1, 1]
          [4]  ball_dy           normalized to [-1, 1]
          [5]  ball_x - paddle_x normalized to [-1, 1]
          [6]  bricks_remaining  normalized to [0, 1]
        
        Deliberately compact: the agent needs to track the ball and
        position the paddle. Individual brick positions are not needed
        for the core skill — the ball physics handle brick interaction.
        """
        state = np.zeros(7, dtype=np.float32)
        
        if self.paddle:
            state[0] = self.paddle.cx / SCREEN_WIDTH
        
        if self.ball:
            state[1] = self.ball.cx / SCREEN_WIDTH
            state[2] = self.ball.cy / SCREEN_HEIGHT
            
            # Normalize velocity to [-1, 1]
            speed = BASE_BALL_SPEED if BASE_BALL_SPEED > 0 else 1.0
            state[3] = np.clip(self.ball.dx / speed, -1.0, 1.0)
            state[4] = np.clip(self.ball.dy / speed, -1.0, 1.0)
            
            # Relative horizontal distance (key feature for tracking)
            if self.paddle:
                state[5] = np.clip(
                    (self.ball.cx - self.paddle.cx) / (SCREEN_WIDTH / 2),
                    -1.0, 1.0
                )
        
        # Brick progress
        if self.initial_brick_count > 0:
            state[6] = len(self.bricks) / self.initial_brick_count
        
        return state


# ==========================================================================
# ARCADE GAME (for manual play only)
# ==========================================================================
class MyGame(arcade.Window if HAS_ARCADE else object):
    """
    Arcade-based game for manual play with sprite graphics.
    Physics synchronized with HeadlessGame.
    """

    def __init__(
        self,
        *,
        max_lives: int = 3,
        random_brick_gaps: bool = False,
        random_ball_angle: bool = False,
        speed_increase: bool = False,
        visible: bool = True,
    ):
        if not HAS_ARCADE:
            raise RuntimeError("arcade is required for MyGame.")

        super().__init__(SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE, visible=visible)
        
        # Sprite lists
        self.paddle: Optional[arcade.Sprite] = None
        self.ball: Optional[arcade.Sprite] = None
        self.bricks: arcade.SpriteList = arcade.SpriteList()
        self.paddle_list: arcade.SpriteList = arcade.SpriteList()
        self.ball_list: arcade.SpriteList = arcade.SpriteList()
        self.background: Optional[arcade.Texture] = None

        # UI elements
        self.score_text: Optional[arcade.Text] = None
        self.lives_text: Optional[arcade.Text] = None
        self.message_text: Optional[arcade.Text] = None

        # Game state
        self.score: int = 0
        self.last_score: int = 0
        self.last_lives: int = max_lives
        self.last_paddle_hits: int = 0
        self.game_state: str = "serve"
        self.paddle_hit_count: int = 0
        self.initial_brick_count: int = 0

        # Settings
        self.max_lives = max_lives
        self.lives: int = max_lives
        self.random_brick_gaps = random_brick_gaps
        self.random_ball_angle = random_ball_angle
        self.speed_increase = speed_increase
        self._serve_count: int = 0
        self._bricks_destroyed: int = 0

        # Render cache
        self._image_dirty: bool = True
        self._cached_image: Optional[np.ndarray] = None

        self.setup(reset_bricks=True, reset_lives=True, reset_score=True)

    def setup(self, *, reset_bricks=True, reset_lives=True, reset_score=False):
        """Initialize or reset game."""
        if reset_score:
            self.score = 0
        if reset_lives:
            self.lives = self.max_lives
            self.last_lives = self.max_lives
        if reset_bricks:
            self.bricks = arcade.SpriteList()
            self._bricks_destroyed = 0

        # Load background
        self.background = arcade.load_texture("images/background.png")

        # Create paddle
        self.paddle_list = arcade.SpriteList()
        self.paddle = arcade.Sprite("images/paddle.png", scale=0.2)
        self.paddle.center_x = SCREEN_WIDTH // 2
        self.paddle.center_y = PADDLE_Y
        self.paddle.change_x = 0
        self.paddle_list.append(self.paddle)

        # Create ball
        self.ball_list = arcade.SpriteList()
        self.ball = arcade.Sprite("images/ball.png", scale=0.05)
        self._position_ball_on_paddle()
        self.ball_list.append(self.ball)

        # Reset tracking
        self.paddle_hit_count = 0
        self.last_paddle_hits = 0

        # Create UI
        self.score_text = arcade.Text(
            f"Score: {self.score}", 10, SCREEN_HEIGHT - 30,
            arcade.color.WHITE, 14
        )
        self.lives_text = arcade.Text(
            f"Lives: {self.lives}", SCREEN_WIDTH - 100, SCREEN_HEIGHT - 30,
            arcade.color.WHITE, 14
        )
        self.message_text = arcade.Text(
            "", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2,
            arcade.color.WHITE, 16, anchor_x="center"
        )

        # Create bricks
        if reset_bricks:
            self._create_bricks()

        self.last_score = self.score
        self.game_state = "serve"
        self._image_dirty = True
        self._cached_image = None

    def _create_bricks(self) -> None:
        """Create brick layout matching HeadlessGame."""
        total_bricks_width = (
            BRICK_COLUMNS * BRICK_WIDTH
            + (BRICK_COLUMNS - 1) * BRICK_SPACING
        )
        offset_x = (SCREEN_WIDTH - total_bricks_width) / 2 + BRICK_WIDTH / 2

        for row in range(BRICK_ROWS):
            skip_cols: Set[int] = set()
            if self.random_brick_gaps:
                n_skip = random.randint(0, 3)
                skip_cols = set(random.sample(range(BRICK_COLUMNS), n_skip))

            for col in range(BRICK_COLUMNS):
                if col in skip_cols:
                    continue
                brick = arcade.Sprite("images/brick.png", scale=0.1)
                brick.center_x = offset_x + col * (BRICK_WIDTH + BRICK_SPACING)
                brick.center_y = SCREEN_HEIGHT - BRICK_TOP_OFFSET - row * (BRICK_HEIGHT + BRICK_SPACING)
                self.bricks.append(brick)

        self.initial_brick_count = len(self.bricks)

    def on_draw(self):
        """Render the game."""
        self.clear()
        
        if self.background:
            arcade.draw_texture_rect(
                self.background,
                arcade.LBWH(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT)
            )
        
        self.paddle_list.draw()
        self.ball_list.draw()
        self.bricks.draw()
        
        if self.score_text:
            self.score_text.text = f"Score: {self.score}"
            self.score_text.draw()
        if self.lives_text:
            self.lives_text.text = f"Lives: {self.lives}"
            self.lives_text.draw()
        if self.message_text:
            if self.game_state == "serve":
                self.message_text.text = "Press SPACE to serve"
                self.message_text.draw()
            elif self.game_state == "won":
                self.message_text.text = "You won! Press R to restart"
                self.message_text.draw()
            elif self.game_state == "lost":
                self.message_text.text = "Game over! Press R to restart"
                self.message_text.draw()

    def on_key_press(self, key, modifiers):
        """Handle key press."""
        if not self.paddle:
            return
            
        if key == arcade.key.LEFT:
            self.paddle.change_x = -PADDLE_SPEED
        elif key == arcade.key.RIGHT:
            self.paddle.change_x = PADDLE_SPEED
        elif key == arcade.key.SPACE and self.game_state == "serve":
            self._launch_ball()
        elif key == arcade.key.R:
            self.reset_game(keep_score=False)
        elif key == arcade.key.ESCAPE:
            self.close()

    def on_key_release(self, key, modifiers):
        """Handle key release."""
        if not self.paddle:
            return
        if key in (arcade.key.LEFT, arcade.key.RIGHT):
            self.paddle.change_x = 0

    def on_update(self, delta_time):
        """Update game state."""
        self._advance_state(delta_time)

    def _get_ball_speed_multiplier(self) -> float:
        """Get speed multiplier based on progress."""
        if not self.speed_increase or self.initial_brick_count == 0:
            return 1.0
        return 1.0 + 0.25 * (self._bricks_destroyed / self.initial_brick_count)

    def _advance_state(self, delta_time):
        """Advance physics (synced with HeadlessGame)."""
        if not (self.paddle and self.ball):
            return

        self.paddle.center_x += self.paddle.change_x
        if self.paddle.left < 0:
            self.paddle.left = 0
        elif self.paddle.right > SCREEN_WIDTH:
            self.paddle.right = SCREEN_WIDTH

        if self.game_state == "serve":
            self._position_ball_on_paddle()
            return

        if self.game_state != "running":
            return

        speed_mult = self._get_ball_speed_multiplier()
        self.ball.center_x += self.ball.change_x * speed_mult
        self.ball.center_y += self.ball.change_y * speed_mult

        if self.ball.left < 0:
            self.ball.left = 0
            self.ball.change_x = abs(self.ball.change_x)
        elif self.ball.right > SCREEN_WIDTH:
            self.ball.right = SCREEN_WIDTH
            self.ball.change_x = -abs(self.ball.change_x)

        if self.ball.top > SCREEN_HEIGHT:
            self.ball.top = SCREEN_HEIGHT
            self.ball.change_y = -abs(self.ball.change_y)

        if self.ball.bottom < 0:
            self._lose_life()
            return

        if self.ball.collides_with_sprite(self.paddle) and self.ball.change_y < 0:
            self._handle_paddle_hit()

        self._handle_brick_collisions()

        self._image_dirty = True

        if len(self.bricks) == 0:
            self.game_state = "won"

    def _handle_paddle_hit(self) -> None:
        """Handle ball-paddle collision."""
        if not (self.ball and self.paddle):
            return
            
        self.ball.bottom = self.paddle.top + 1
        
        offset = (self.ball.center_x - self.paddle.center_x) / (self.paddle.width / 2)
        offset = max(-0.9, min(0.9, offset))
        angle = math.radians(90 - offset * 45)
        
        speed = BASE_BALL_SPEED
        self.ball.change_x = speed * math.cos(angle)
        self.ball.change_y = abs(speed * math.sin(angle))
        
        self.paddle_hit_count += 1

    def _handle_brick_collisions(self) -> None:
        """Handle ball-brick collisions."""
        if not self.ball:
            return
            
        hits = arcade.check_for_collision_with_list(self.ball, self.bricks)
        if not hits:
            return

        brick = hits[0]
        
        overlap_left = self.ball.right - brick.left
        overlap_right = brick.right - self.ball.left
        overlap_bottom = self.ball.top - brick.bottom
        overlap_top = brick.top - self.ball.bottom

        min_x = min(overlap_left, overlap_right)
        min_y = min(overlap_bottom, overlap_top)

        if min_x < min_y:
            self.ball.change_x *= -1
        else:
            self.ball.change_y *= -1

        brick.remove_from_sprite_lists()
        self.score += 10
        self._bricks_destroyed += 1

    def _position_ball_on_paddle(self) -> None:
        """Position ball on top of paddle."""
        if not (self.paddle and self.ball):
            return
        self.ball.center_x = self.paddle.center_x
        self.ball.center_y = self.paddle.top + self.ball.height / 2 + 5
        self.ball.change_x = 0
        self.ball.change_y = 0

    def _launch_ball(self) -> None:
        """Launch ball from paddle."""
        if not self.ball:
            return

        self._serve_count += 1
        speed = BASE_BALL_SPEED

        if self.random_ball_angle:
            angle = math.radians(random.uniform(60, 80))
            self.ball.change_y = speed * math.sin(angle)
            self.ball.change_x = random.choice([-1, 1]) * speed * math.cos(angle)
        else:
            angle = math.radians(63)
            self.ball.change_y = speed * math.sin(angle)
            direction = 1 if (self._serve_count % 2 == 0) else -1
            self.ball.change_x = direction * speed * math.cos(angle)

        self.game_state = "running"

    def _lose_life(self) -> None:
        """Handle losing a life."""
        self.lives -= 1
        
        if self.lives <= 0:
            self.game_state = "lost"
            return

        if self.paddle:
            self.paddle.center_x = SCREEN_WIDTH // 2
            self.paddle.change_x = 0
        self.game_state = "serve"
        self._position_ball_on_paddle()

    def reset_game(self, keep_score=True) -> None:
        """Reset game for new episode."""
        self.setup(reset_bricks=True, reset_lives=True, reset_score=not keep_score)

    def apply_action(self, action: int) -> Tuple[float, bool]:
        """Apply action (for programmatic control)."""
        if not self.paddle:
            return 0.0, True

        if action == 0:
            self.paddle.change_x = -PADDLE_SPEED
        elif action == 1:
            self.paddle.change_x = PADDLE_SPEED
        elif action == 2:
            self.paddle.change_x = 0

        if self.game_state == "serve":
            self._launch_ball()

        self._advance_state(1 / 60.0)
        
        reward = self.calculate_reward()
        done = self.game_state in ("won", "lost")
        return reward, done

    def calculate_reward(self) -> float:
        """Calculate reward (synced with HeadlessGame)."""
        reward = 0.0

        if not (self.paddle and self.ball):
            return reward

        # Brick rewards
        delta_score = self.score - self.last_score
        self.last_score = self.score
        bricks_hit = delta_score // 10

        if bricks_hit > 0:
            reward += bricks_hit * REWARD_BRICK

        # Paddle hit reward
        paddle_hits_this_step = self.paddle_hit_count - self.last_paddle_hits
        self.last_paddle_hits = self.paddle_hit_count
        if paddle_hits_this_step > 0:
            reward += paddle_hits_this_step * REWARD_PADDLE_HIT

        # Life loss penalty
        lives_lost = self.last_lives - self.lives
        if lives_lost > 0:
            reward += lives_lost * REWARD_LIFE_LOST
        self.last_lives = self.lives

        # Terminal rewards
        if self.game_state == "lost":
            reward += REWARD_GAME_LOST
        elif self.game_state == "won":
            reward += REWARD_GAME_WON

        return reward

    def get_image(self) -> np.ndarray:
        """Get observation image (uses arcade rendering)."""
        if not self._image_dirty and self._cached_image is not None:
            return self._cached_image

        self.on_draw()
        self.flip()
        image = arcade.get_image()
        arr = np.array(image)
        
        if arr.shape[-1] == 4:
            arr = arr[:, :, :3]
            
        self._cached_image = arr
        self._image_dirty = False
        return arr


# ==========================================================================
# ENTRY POINT
# ==========================================================================
def main() -> None:
    """Run game in manual play mode."""
    if not HAS_ARCADE:
        print("arcade required for manual play. Install: pip install arcade")
        return
        
    window = MyGame(
        visible=True,
        random_brick_gaps=True,
        random_ball_angle=True,
        speed_increase=True,
    )
    arcade.run()


if __name__ == "__main__":
    main()