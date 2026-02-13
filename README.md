# BreakOut RL

Training PPO and DQN agents to play a custom Breakout game, built from scratch in Python. The project started with DQN, which solved a static board perfectly — and then failed completely once randomization was introduced. The search for an agent that could actually generalize led to PPO with state observations, and the process surfaced practical lessons about algorithm selection, observation design, reward shaping, and the gap between memorization and genuine skill learning.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.2+-green)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-orange)

---

<table>
<tr>
<td align="center"><b>PPO Agent (Randomized Environment)</b></td>
<td align="center"><b>DQN Agent (Static Environment)</b></td>
</tr>
<tr>
<td align="center"><img src="demos/ppo_gameplay.gif" width="400"/></td>
<td align="center"><img src="demos/dqn_gameplay.gif" width="400"/></td>
</tr>
</table>

## Results

| Metric | PPO (state obs, randomized env) | DQN (pixel obs, static env) |
|---|---|---|
| Win Rate | 96-100% | 100% |
| Mean Reward | 586 +/- 36 | 643 +/- 0 |
| Bricks Cleared | 42.1 / ~42.5 avg | 50 / 50 |
| Training Time | ~30 min | ~2 hours |
| Total Steps | 6M | 2M |
| Observation | 7D state vector | 4x84x84 grayscale frames |
| Generalizes to new layouts | Yes | No |

These results reflect a development process, not a planned parallel comparison. The project started with DQN on a static layout, where it achieved flawless play by memorizing a single trajectory — literally zero reward variance across 200 test episodes. Adding randomization to test real generalization broke DQN entirely: it could not exceed 25% win rate even after extensive retraining. That failure motivated the switch to PPO, which learned a genuine ball-tracking policy that transfers across any layout.

## Quick Start

### Install

    git clone https://github.com/BlownSugar/BreakOutRL.git
    cd BreakOutRL
    pip install -r requirements.txt

### Watch trained agents

    # PPO on randomized environment
    python evaluate.py --mode play --model models/ppo_best_winrate

    # DQN on static environment
    python evaluate.py --mode play --model models/dqn_best_winrate --deterministic-env

The viewer has speed controls (slow/normal/fast/turbo), deterministic/stochastic policy toggle, and a live HUD with score, lives, and rolling win rate.

### Run benchmarks

    # PPO: 200 episodes across 12 parallel envs
    python evaluate.py --mode bench --model models/ppo_best_winrate --episodes 200 --n-envs 12

    # DQN: 200 episodes on static layout
    python evaluate.py --mode bench --model models/dqn_best_winrate --deterministic-env --episodes 200

### Train from scratch

    # PPO with state observations (~30 min on CPU)
    python train_ppo.py --state-obs --timesteps 6000000 --n-envs 12

    # DQN with pixel observations (~2 hours, GPU recommended)
    python train_dqn.py --timesteps 2000000 --n-envs 8

### Verify model integrity

    python verify_ppo.py --model models/ppo_best_winrate
    python verify_dqn.py --model models/dqn_best_winrate

## How It Works

### Game Engine

The game has two backends sharing identical physics (AABB collision detection, overlap-based reflection, angle-controlled paddle bounces, progressive ball speed scaling):

- **HeadlessGame** — Pure NumPy, no OpenGL dependencies. Built for training so that multiple instances can run in parallel without GPU context conflicts. Renders at 160x120, sized for CNN visibility.
- **MyGame** — Arcade library renderer for human play and visual evaluation with sprite graphics. Sprite assets were generated using **quantized Qwen-Image-2512**.

### Environment

Gymnasium-compliant wrapper (env.py) with two observation modes:

**State mode (used for PPO):** A 7-dimensional float vector — paddle_x, ball_x, ball_y, ball_dx, ball_dy, relative_x, bricks_ratio — normalized to [0, 1] for positions and progress, [-1, 1] for velocities and relative offset. Paired with MlpPolicy.

**Pixel mode (used for DQN):** Raw 120x160x3 RGB frames from the headless renderer, then downscaled and frame-stacked (4 frames) to give the CNN velocity information. Paired with CnnPolicy.

Action space: Discrete(3) — left, right, stay.

Randomization (toggled per training run): random brick gaps per row (0-3 missing), random ball launch angle (60-80 degrees), progressive ball speed increase up to 1.25x.

### Reward Function

The final reward uses five event-driven signals and nothing else:

| Event | Reward |
|---|---|
| Brick destroyed | +10.0 |
| Paddle hit | +1.0 |
| Life lost | -5.0 |
| Game lost | -5.0 |
| Game won | +100.0 |

Brick rewards dominate total return (~500 for a full clear), so the only way for the agent to score well is to actually destroy bricks. There are no per-step bonuses. Earlier versions with dense shaping rewards caused significant problems, covered in the findings section.

## Training Details

### PPO

| Parameter | Value |
|---|---|
| Policy | MlpPolicy [128, 128] |
| n_steps | 2048 |
| batch_size | 512 |
| n_epochs | 5 |
| gamma | 0.99 |
| GAE lambda | 0.95 |
| Learning rate | 3e-4 (constant) |
| Clip range | 0.2 |
| Entropy coef | 0.01 |
| Frame skip | 2 |
| Parallel envs | 12 (DummyVecEnv) |
| Device | CPU |

Progression during training:

    Step       Mean Reward    Win Rate    Episode Length
    100K            80           0%            482
    500K           337           8%          2,364
    1M             486          40%          3,800
    2M             537          70%          4,400
    4M             542          82%          4,300
    6M             543          82%          4,246

The 82% train win rate undersells actual performance because of exploration noise during rollouts. Evaluation with deterministic actions gives 96-100%.

CPU turned out faster than GPU here — MLP computation is trivial and the CPU-GPU transfer overhead costs more than it saves. About 2,600 FPS on CPU vs 1,800 on GPU.

### DQN

| Parameter | Value |
|---|---|
| Policy | CnnPolicy (Atari-style CNN) |
| Buffer size | 50,000 |
| Batch size | 64 |
| gamma | 0.99 |
| Learning rate | 1e-4 |
| Epsilon | 1.0 to 0.02 over 30% of training |
| Target update | every 5,000 steps |
| Learning starts | 10,000 |
| Frame skip | 2 |
| Frame stack | 4 |

Progression during training:

    Step       Mean Reward    Bricks    Epsilon
    50K             25           3       0.98
    200K            93          16       0.93
    500K           270          27       0.82
    1M             390          38       0.02
    1.5M           410          47       0.02
    2M             409          50       0.02

DQN learns more slowly overall, needing the full exploration schedule to discover winning strategies. Performance plateaus once epsilon bottoms out around 600K steps.

## Development Findings

Most of what made this project worthwhile came from things that broke, failed, or produced unexpected results.

### The path from DQN to PPO

The project started with DQN as the only algorithm. On a static board with a fixed brick layout and deterministic ball angles, DQN reached 100% win rate with zero variance — every episode played out identically. This raised the obvious question: was the agent playing Breakout, or replaying a recording?

To find out, I added randomization — random brick gaps per row and random ball launch angles. The same trained agent dropped to 18% win rate. Retraining from scratch on the randomized environment did not help. After over 10 hours of cumulative training across multiple runs — with different reward functions, hyperparameter sweeps, and network sizes — DQN could not exceed ~25% win rate on randomized layouts.

The problem was structural. DQN's replay buffer mixes transitions from many different layouts, and the Q-network cannot generalize across them well enough through pixel observations alone. A collision detection bug discovered during this process (covered below) was also silently capping the ceiling by making ball trajectories partially unpredictable. But even after fixing the physics, DQN on randomized layouts remained stuck.

Switching to PPO addressed the core issue. On-policy data collection means every training batch reflects the current layout, with no stale transitions from past configurations. Initial PPO training used pixel observations, which plateaued around 60% win rate — the ball was too small at 84x84 resolution for reliable CNN detection. Replacing pixels with a 7D state vector removed the bottleneck, and PPO reached 96-100% win rate in about 30 minutes on CPU.

The DQN model trained on the static layout is included in the final results because its zero-variance perfect play illustrates memorization vs generalization more clearly than any planned experiment could.

### Observation design had more impact than any hyperparameter change

Early PPO training used pixel observations (84x84 grayscale, 4-frame stack). After several hours of training it plateaued around 60% win rate. The root cause was straightforward: the game renders at 1024x576, and after downscaling to 84x84 the ball (~16px originally) becomes roughly 1-2 pixels. Bilinear interpolation often destroys it entirely. The CNN had to learn to detect the ball from near-invisible cues before it could learn to track it, and that detection task ate most of the network capacity and training budget.

Replacing pixel input with a 7D state vector — giving the network direct access to ball position, velocity, paddle position, and brick progress — removed the detection problem completely.

| Metric | Pixel obs (CNN) | State obs (MLP) |
|---|---|---|
| Time to 80%+ win rate | 4+ hours | ~30 min |
| Final win rate | ~60% | 96-100% |
| Training FPS | ~500 | ~2,600 |

For tasks where the relevant state can be extracted directly, there is no practical reason to force the agent to also solve a vision problem. Pixel-based training is valuable when state extraction is not possible, but it comes with a large cost in sample efficiency and performance ceiling.

### DQN memorization vs PPO generalization

The cross-environment comparison captures the core finding:

| Scenario | DQN | PPO |
|---|---|---|
| Static layout | 100% (std=0.0) | 100% (std=7.5) |
| Randomized layout | 18% (std=107) | 96-100% (std=36) |

DQN on the static layout produced exactly zero variance across 200 test episodes — same reward, same episode length, same action sequence every time. PPO on the same static layout wins every game but with slight variation, because it is reacting to the ball rather than replaying a fixed motor sequence.

Zero variance on a fixed test is a warning sign. It means the agent has found a single deterministic solution and is replaying it, which tells nothing about whether it has learned the task in any transferable sense.

### Dense reward shaping made things worse

The reward function went through four iterations before arriving at the current design:

**v1 — Sparse signals only:** +10 per brick, -1 per life. Too sparse for early learning. The agent got almost no gradient signal until it accidentally hit a brick.

**v2 — Dense shaping:** Added per-step bonuses for paddle-ball alignment (+0.02), ball height (+0.01), and survival (+0.01 per step), plus escalating brick rewards and a large win bonus. The agent learned to park the paddle under the ball and stay alive, collecting alignment and survival bonuses while barely clearing bricks. The shaping rewards defined an easier local optimum than the actual objective.

**v3 — Scaled-down signals:** +1 per brick, small step bonus, moderate penalties. Better, but total brick return was too close to the noise floor of PPO's gradient estimates.

**v4 — Final (current):** Five event signals, no per-step noise. Brick reward at +10 makes it the dominant component of total return. The only way to get a high score is to destroy bricks and win.

The problem with dense shaping is subtle: it feels correct to reward the agent for doing things that look right, but those intermediate behaviors are not the same as the objective. An agent that maximizes alignment and survival bonuses is solving a different optimization problem than an agent that maximizes brick destruction. And the shaped version is easier to exploit, so the agent converges to it.

### A collision detection bug silently limited the performance ceiling

An early version of the physics had an inverted collision check — it tested whether the ball center was outside the brick bounds, which is trivially true during any collision since the ball overlaps the brick. This produced semi-random reflections that were especially chaotic in the endgame when the ball is fast and few bricks remain.

The tricky part: the game still worked. Bricks broke, the ball bounced, episodes played out normally. The agent learned something. But its ceiling was capped by physics it could not predict, and no hyperparameter change could fix that. After implementing proper overlap-based collision resolution, the same training setup produced significantly better agents.

The lesson: environment bugs that produce noisy but plausible behavior are the hardest to find in RL, because they look like algorithm or tuning problems. Always test the environment independently before blaming the agent.

### PPO and DQN fit different environment types

The architectural difference that mattered most was data freshness. DQN's replay buffer mixes transitions from many different layouts — an advantage in stable environments but a liability when the environment changes every episode. PPO discards data after each update, which is wasteful but means every training batch reflects the current layout with no stale transitions.

| Aspect | PPO (state) | DQN (pixel) |
|---|---|---|
| Training FPS | 2,600 | 290 |
| Steps to first win | ~200K | ~800K |
| Steps to 80%+ win rate | ~2M | only on static layout |
| Memory usage | ~200 MB | ~3 GB |
| GPU needed | No | Recommended |

This tradeoff explains why DQN excelled on the static layout (replay gives free sample efficiency) and collapsed on randomized ones (replay poisons the training signal with outdated layout information).

### Other things that did not work

- **55-dimensional state vector with per-brick flags:** Each of the 50 possible brick positions got a boolean, plus 5 dynamics features. Under randomized gaps this created a high-dimensional combinatorial input. The 7D vector with a single bricks_ratio scalar worked much better.
- **Truncation penalties:** Penalizing the agent for hitting the episode step limit was supposed to encourage faster play. It instead taught the agent to rush through the endgame, where careful paddle positioning matters most.
- **Learning rate decay:** Linear decay from 3e-4 to 5e-5 for PPO. No measurable improvement over holding 3e-4 constant.
- **Higher gamma (0.995):** Tried for DQN to help propagate the distant win bonus. At gamma=0.995, a reward 1000 steps away is still discounted to 0.007 — marginal improvement over 0.99. In practice the per-brick signals at gamma=0.99 were sufficient and the higher gamma just added noise to value estimates.
- **Resuming training across render backends:** Loading CNN weights trained on arcade sprites and continuing training on headless flat-color rendering failed on the first update. The visual domain shift invalidated every learned feature. Had to retrain from scratch.

### Infrastructure choices that turned out to matter

**Headless engine:** The arcade library uses OpenGL, and running multiple instances caused context conflicts. The NumPy-only headless backend solved this and enabled 12 parallel environments.

**Frame skip = 2:** At skip=1, the agent has very fine control but training is slow. At skip=4+, the ball moves too far between decisions and starts teleporting from the agent's perspective. Skip=2 was a reasonable trade-off — the ball moves about 10 game units per action, enough to track without missing events.

**DummyVecEnv over SubprocVecEnv for state PPO:** With state observations the per-step environment cost is negligible, so the IPC overhead of SubprocVecEnv actually made it 20-30% slower than running everything in one process.

## Final Performance Summary

| Model | Environment | Win Rate | Reward (mean +/- std) | Bricks | Ep Length |
|---|---|---|---|---|---|
| PPO (state) | Randomized | 96-100% | 586 +/- 36 | 42.1 | 5,395 |
| PPO (state) | Static | 100% | 666 +/- 7.5 | 50.0 | 6,310 |
| DQN (pixel) | Static | 100% | 643 +/- 0.0 | 50.0 | 3,700 |
| DQN (pixel) | Randomized | 18% | 406 +/- 107 | 35.6 | 3,318 |

Both models pass automated verification suites — PPO: 11/11 tests, DQN: 12/12 tests — covering model loading, pipeline consistency, action effects, reward structure, termination conditions, prediction determinism, value/Q-value sanity, and win rate benchmarks.

## Project Structure

    BreakOutRL/
        game.py                  # Game engine (HeadlessGame + MyGame)
        env.py                   # Gymnasium environment wrapper
        train_ppo.py             # PPO training
        train_dqn.py             # DQN training
        evaluate.py              # Play viewer + benchmark tool
        verify_ppo.py            # PPO verification suite (11 tests)
        verify_dqn.py            # DQN verification suite (12 tests)
        export_training_logs.py  # TensorBoard log exporter
        requirements.txt
        images/                  # Sprite assets
        demos/                   # Gameplay GIFs
        models/                  # Trained model weights
            ppo_best_winrate.zip
            dqn_best_winrate.zip
        logs/                    # TensorBoard training logs

## Requirements

- Python 3.10+
- PyTorch 2.1+
- About 4 GB RAM minimum
- GPU recommended for DQN pixel training, not needed for PPO state training

Full dependency list in requirements.txt.
