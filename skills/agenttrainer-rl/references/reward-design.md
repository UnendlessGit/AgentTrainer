# Reward design: from "what the user wants" to rewards that teach it

The model maximises the **total reward of an episode**. It will find the cheapest way to get it,
including ways nobody intended. Design the rewards so the cheapest way *is* the intended behaviour.

## Contents
1. Turning the user's words into a reward table
2. The rules that matter most
3. Sizes (how big each reward should be)
4. Ending episodes
5. Inputs (what the model is told besides the picture)
6. Exploit hunt: checks before handing over
7. Recipes: driving, obby/platformer, collecting, combat, survival, browser/puzzle
8. When training stalls: reading the curves

## 1. From words to a table

Write this table (show it to the user when the task isn't trivial) before writing any code:

| Event / signal | Reward | When | Why |
|---|---|---|---|
| progress along the track | +0.1 per stud closer to the next checkpoint | every frame (delta) | dense guide |
| reaching a checkpoint (each once per lap) | +2 | on touch | milestone |
| finishing the lap | +10, end `success` | on finish | the goal |
| hitting a wall | −0.5 | on contact (cooldown 0.5 s) | discourage |
| flipping or leaving the map | −5, end `failure` | on detection | unrecoverable |
| time | −0.02 per second | every frame | hurry |
| episode limit | 60 s, end `timeout` | | |

Map the user's words:
- "Reward X" becomes a **progress reward** (dense) if X is gradual, such as getting closer,
  going faster along the route or gaining height. It becomes a **milestone bonus** if X is an
  event, such as a coin, checkpoint, kill or goal.
- "Don't reward Y" means **remove whatever currently pays for Y**. Look for an existing
  reward that accidentally pays for it. "Don't reward spinning in place" usually means speed is
  rewarded instead of progress. Don't add a penalty for Y unless Y still happens.
- "Punish Z" becomes a **penalty**. If Z makes the rest of the episode pointless (death, flipped
  car, fell off), make it **penalty + end `failure`**.
- "Fast" or "efficient" becomes a small **time cost** per second, or a bonus that shrinks with time.
- "Smooth" or "natural" becomes a tiny cost on jerky input changes or on airtime. Use it sparingly:
  it competes with the main goal.

## 2. The rules that matter most

1. **Reward progress as a change, not a level.** Pay `(previousDistance - distance) * k` each
   frame, not `-distance` or `+1 while close`. A change-based progress reward can't be farmed
   by circling: going back costs exactly what going forward earned. This is potential-based
   shaping, and it doesn't change what the best behaviour is.
2. **Milestones pay once.** Each checkpoint or coin pays once per episode, or once per lap, in order.
   Otherwise the model learns to touch the same checkpoint back and forth.
3. **Penalties smaller than the goal.** If dying costs more than the whole route earns, the
   model learns to stand still. Rule of thumb: a well-played episode should total clearly
   positive; doing nothing, slightly negative; dying early, clearly negative.
4. **Never reward raw speed or raw activity** ("+ per second moving", "+ per key press") unless
   that *is* the goal. Reward speed **along the intended direction** (velocity · route
   tangent), or simply progress.
5. **Make the goal reachable early.** If random play never reaches the reward, nothing is
   learned. Start with short, easy episodes: a near goal, a short track section, spawns
   close to the target. Widen them as it improves (curriculum: e.g. `distance = 10 + 2 *
   successesSoFar`, capped).
6. **Randomise starts.** Vary the spawn point, heading, target position and checkpoint order
   where it makes sense. Fixed starts teach a memorised sequence that breaks at the first change.
7. **Keep rewards stable once training has begun.** AgentTrainer keeps the reward scale and the
   "best" checkpoints per model. A big change to magnitudes makes earlier "best" numbers
   meaningless and the scale needs a few updates to adapt. For small tweaks, just continue.
   After a redesign, tell the user that the "RL best" checkpoint is from the old rewards.
8. **Same rules for every episode.** Rewards depend only on what happens in the game, never
   on wall-clock time, frame rate or the episode number (except an explicit curriculum).
   Multiply per-frame rewards by `dt`.

## 3. Sizes

- AgentTrainer normalises rewards by a running scale, so absolute size matters less than
  **ratios**. Still, keep a good episode in the range of about +5 to +50 and per-frame shaping
  small. Keep shaping well below the milestones, roughly 10–30 % of an episode's total.
- **Reward horizon** (Models › RL Training): a reward this many seconds away counts half. Set it
  to about the typical delay between a decision and its pay-off:
  - 2–4 s for reflex games (dodging);
  - 6 s, the default, for walking to targets;
  - 10–20 s for driving a track where you brake now to win a corner later.
  
  Dense progress rewards let you keep it short.
- Time cost: about 1–5 % of the success bonus per second of a typical episode.

## 4. Ending episodes

- **Success** when the goal is done (finish line, target reached, level cleared).
- **Failure** for unrecoverable states: death, fell off, flipped, out of bounds, wrong way for
  over 3 s, **stuck** (no progress for N seconds, e.g. 4–8 s). Ending stuck episodes early is
  one of the biggest speed-ups: the model stops wasting minutes pressed against a wall.
- **Timeout** from the time limit. Always set one: about 1.5–2× how long a decent attempt takes.
  It can scale with the task size (`6 + distance * 0.25` s in the pad example).
- **Reset fully:** position, velocity, rotation, health, collected items, opponents, timers and
  camera. Any leftover state from the last episode is noise the model can't see.

## 5. Inputs (observations)

The model **sees the game picture** and gets your inputs on top. Inputs are for what is hard or
impossible to see:

- Where the goal or next checkpoint is **relative to the controlled object or camera**
  (right/forward/up offsets plus distance). Use the frame the controls act in: for WASD on foot
  in Roblox that's the camera's flat right/forward; for a car it's the car's own frame.
- The object's own velocity in that frame, angular speed, whether it's grounded or airborne.
- Exact quantities shown small or not at all: speed, health, ammo, lap progress (0…1), the angle
  of the track ahead at a few look-ahead distances (great for driving).
- **Not** the answer itself ("the correct key to press") and not absolute world coordinates.
  Those don't carry over between maps or spawn points.
- Give every input a **realistic range** `[min, max]`. Values outside are clipped and look all
  the same. The RL Training view shows each value live and turns it orange at the edge.
- Usually 4–20 inputs. More isn't better.

**Extra windows (several cameras).** AgentTrainer can also show the model up to 4 extra windows
besides the main one. Right-click a window in Record, Run or RL Training to give it a number
(1–4), and in Models › Vision & language › Extra windows say which numbers the model watches. For example, Roblox
clients whose cameras are fixed to the car's rear and sides. Suggest them when the task needs to
see what the main camera can't: traffic behind, a blind corner, the ground under a jumping
character.
- They're windows, not inputs: the game only has to point each client's camera.
- Every client runs the game, but rewards and episode ends come only from the **main** window's
  data bar. Run the environment script on the main client only; camera clients just set their
  camera. AgentTrainer blacks out any bar it finds in a camera view anyway.
- Camera windows can sit behind other windows but must stay open (not minimised).

## 6. Exploit hunt: do this before handing over

Play or simulate these policies and compare the episode totals:

| Policy | Expect |
|---|---|
| do nothing | slightly negative, or ≈ 0 |
| random keys | below "do nothing + a bit", never high |
| hold forward only | some progress, not a full score |
| spin or circle in place | ≈ do nothing (if not, a speed or progress reward leaks) |
| go back and forth over a checkpoint | no extra reward after the first touch |
| hug or press a wall | stuck detection ends it as failure |
| die immediately | clearly worse than do nothing |
| a decent human attempt | clearly the best |

Also check:
- rewards are only added while `playing`;
- the final bonus is added before `endEpisode`;
- no reward ever arrives as NaN or infinite;
- the per-frame reward uses `dt`.

## 7. Recipes

**Driving or racing** (car, kart, boat):
- Inputs: speed along the car's forward axis, sideways slip, angular speed, track direction
  relative to the car at 10/30/60 studs ahead (angles), distance from the centre line, lap
  progress.
- Rewards:
  - progress along the track centre line (arc length gained × k), minus progress lost;
  - checkpoint bonuses in order;
  - finish bonus with `success`;
  - wall contact −small (with a cooldown);
  - off track for > 2 s, flipped or wrong way > 3 s gives `failure`;
  - stuck at < 2 speed for 4 s gives `failure`.
- Horizon 10–15 s. Never pay for speed itself.

**Obby, platformer, parkour**:
- Inputs: next platform or checkpoint offset in the camera frame, own velocity, grounded flag,
  height above the last checkpoint.
- Rewards:
  - progress toward the next checkpoint (delta distance);
  - a bonus per new stage;
  - falling into the void gives a small penalty and `failure`;
  - the final stage gives `success`.
- Curriculum: spawn at random earlier stages, or start at the last stage reached.

**Collecting** (coins, orbs):
- Inputs: nearest 1–3 items' offsets and distances, items left.
- Rewards: +1 per item (each once); a small delta-distance reward to the nearest uncollected
  item; a time cost; `success` when all are collected.

**Combat or aiming**:
- Inputs: target offset or angle relative to the aim direction, distance, own health, target
  health, cooldown ready.
- Rewards: damage dealt (+), damage taken (−, a bit smaller), a kill bonus, death gives
  `failure`.
- Aim needs mouse actions on the model. Tell the user to enable mouse movement in Models › Actions.

**Survival or dodging**:
- Rewards: +small per second alive, a hit gives a penalty or `failure`.
- Short horizon (2–4 s). Inputs: nearest threats' offsets and velocities.

**Browser or puzzle** (2048-like, snake, flappy):
- Rewards: score delta (as the running total), game over gives `failure`.
- Inputs: whatever the picture shows poorly (next piece, exact gaps).
- Most of these are fine on vision plus 2–6 inputs.

## 8. Reading the curves (RL Training view)

- **Episodes chart flat near the "do nothing" value:** the goal is too hard to reach by chance.
  Make it easier (curriculum), add dense progress shaping or raise Exploration.
- **Rises, then collapses:** the learning speed is too high, or "stay near start" is too low for a
  pretrained model. Use Careful.
- **High reward but the behaviour looks wrong:** an exploit. Rerun the section 6 table and fix
  the reward, not the model.
- **"Value explains" stays below 0 for many updates:** the rewards are noisy or delayed. Use
  denser shaping, a longer horizon, or inputs that reveal what drives the reward.
