---
name: agenttrainer-rl
description: Turn any game into an AgentTrainer RL Training environment from a plain description of what the AI should be rewarded for, not rewarded for, and punished for. Designs the reward function (progress shaping, milestones, penalties, episode ends, time limits, curriculum, exploit checks), picks the inputs the AI gets, writes the code in the game's engine (Roblox via the AgentTrainerEnv module and Studio MCP; Unity, Unreal, Godot, browser/web or anything else by porting the data-bar protocol), verifies the bar decodes from a screenshot, and tells the user which AgentTrainer settings to use. Use whenever the user wants to train an AI or agent by reinforcement learning or rewards in a game ("reward the AI for...", "punish it when...", "make an RL environment", "teach the AI to drive/race/parkour/fight/collect", "set up RL training for my game"), mentions AgentTrainer, RL Training, the data bar or AgentTrainerEnv, or wants to fix rewards that the AI exploits or that don't learn, even if they don't say "skill".
---

# AgentTrainer RL environments

The user describes **what the AI should want**. You do everything else:
- turn that into a sound reward design;
- write it into their game in that game's engine;
- prove AgentTrainer can read it;
- tell them how to train.

How it works: AgentTrainer is a macOS app that plays games through screen capture plus
keyboard and mouse. In **RL Training** it learns from rewards (PPO). Everything learning needs
comes from the game itself, through a black and white **data bar** drawn along the bottom of the
game's screen:
- the episode state;
- the running reward total;
- the time left;
- a few extra inputs.

AgentTrainer presses **F8** when it is ready for the next episode. It blacks the bar out before
the model sees the picture. **The game decides all reward logic; AgentTrainer never needs changes.**

## Workflow

Do all of these steps unless the user asks for less.

### 1. Turn the request into a spec

From the user's words, extract:
- **goal**;
- **rewards** (what is good);
- **not rewarded** (what must not pay);
- **penalties**;
- **when an episode ends** (success / failure);
- **time limit**;
- **how the world resets**, and what varies between episodes;
- **what the AI controls** (which keys, whether it uses the mouse).

Fill gaps with sensible defaults from `references/reward-design.md`. Ask **one** round of short
questions only when an answer would change the design, e.g. "Should hitting a wall end the
attempt, or only cost points?". Otherwise state your assumptions and go on.

For anything beyond a toy, show the user the **reward table** (format in reward-design.md §1)
before building. Keep it short.

### 2. Find the game and its engine

| Signs | Engine | Build with |
|---|---|---|
| Roblox Studio MCP tools available, `.rbxl(x)`, `default.project.json` (Rojo), `.lua(u)` under `src/` | Roblox | `references/roblox.md` |
| `index.html`, `package.json` with Phaser/Pixi/Three, `.js/.ts` game loop | Web | `assets/web/agenttrainer-env.js` + `references/porting.md` |
| `Assets/`, `ProjectSettings/`, `.cs` | Unity | `references/porting.md` |
| `.uproject`, `Source/`, Blueprints | Unreal | `references/porting.md` |
| `project.godot` | Godot | `references/porting.md` |
| anything else | port it | `references/porting.md` + `references/protocol.md` |

Read the game's existing code to find the hooks before designing: player and character
objects, checkpoints, laps, finish lines, damage, death, score, round and reset systems, and
spawns. Reuse them. Don't rebuild what the game already tracks.

### 3. Design rewards, ends and inputs

Read `references/reward-design.md` and apply it. In short:
- progress rewards as **deltas**;
- milestones **once**;
- penalties **smaller than the goal**;
- end unrecoverable states (stuck, dead, flipped, off-map) with **failure**;
- always a **time limit**;
- **randomised** starts;
- an easy start (curriculum) if the goal is rarely reached by chance;
- inputs relative to the controlled object or camera, with realistic ranges.

The model also sees the picture, so inputs cover what's hard to see.

### 4. Build it

- **Roblox:** install `AgentTrainerEnv` and write one environment LocalScript (or server rules).
  Follow `references/roblox.md`, including its Studio MCP rules for large scripts and its rule
  never to `require` the module from `execute_luau` during play.
- **Web:** copy `assets/web/agenttrainer-env.js` into the game, `create()` it once and wire the hooks.
- **Other engines:** port the module in the game's language (`references/porting.md`). Check it
  against the test vector from `scripts/rlbar.py vector`.

Keep all task logic in one clearly named environment script or file. Comment its reward table
at the top so the user can tune numbers later.

### 5. Test the logic

Temporarily enable auto-start (`Env.configure({ autoStart = true })` in Roblox,
`create({ autoStart: true })` on the web), or press F8 by hand. Log every episode's end reason and
total. Then run the **exploit hunt** (reward-design.md §6): doing nothing, random input, circling,
farming a checkpoint, wall-hugging, dying early and a decent attempt. Fix the rewards until
the ranking is right. **Turn auto-start off afterwards**; training breaks if the game starts
episodes on its own.

### 6. Test the bar

With the game running and visible, screenshot it 3–5 times ~0.3 s apart and decode:

```bash
screencapture -x /tmp/at1.png; sleep 0.3; screencapture -x /tmp/at2.png; sleep 0.3; screencapture -x /tmp/at3.png
python3 <this skill>/scripts/rlbar.py decode /tmp/at1.png /tmp/at2.png /tmp/at3.png
```

The output should show "bar found", the expected state, episode and reward, and the input names
with live values. If `screencapture` gives a blank or desktop-only image, the terminal lacks Screen
Recording permission: ask the user to take the screenshots (⌘⇧3) and give you the paths. "NO BAR
FOUND" usually means something covers, blurs or rescales the bar (protocol.md §1).

### 7. Hand over

Tell the user, briefly:
1. **What you built:** the reward table, episode ends, time limit, inputs and where the code lives.
2. **The model:** for a game with no recordings, a new Tiny or Small model in Models works. If they
   have Behaviour Training recordings of this game, start from that model; RL then refines it.
   In **Models › Actions**, enable only the keys the task needs (plus mouse movement only if it
   aims or steers with the mouse). Leave out `/` and Return in Roblox (chat).
3. **Settings** in **Models › RL Training** that fit your design:
   - **Reward horizon** ≈ the delay between an action and its pay-off.
   - **Exploration**: higher if success is rare at first.
   - **Learning speed**: Careful for a pretrained model, Fast for a new one.
   - **Decisions per update**: 1k for short episodes, 2k–4k for long ones.
4. **To train:**
   1. Run the game: a Roblox Studio play test or the game window.
   2. Choose that window in the **Run** tab.
   3. Open **Training › RL Training** and press **Start RL Training**, or press **⌘8**.
   
   The Game panel must show "Connected". Keep the game window in front: the user taking over
   or switching windows discards that episode. ⌘8 again stops and saves.
5. **What to watch:**
   - The HUD and the Episodes chart: average reward should climb within the first 10–30 updates
     for easy tasks.
   - **RL best** is kept automatically.
   - If it plateaus at the "do nothing" level, make the start easier or raise Exploration
     (reward-design.md §8).

## Rules

- Never start episodes except on F8 during training. Never leave auto-start on.
- Add a final bonus **before** `endEpisode`. Rewards only count while playing.
- Use `failure` for real game over and `timeout` only for running out of time. They teach different things.
- Input **names are permanent identities** in the model: don't rename them after training starts.
  Add new names instead.
- Don't change reward magnitudes much once a model has trained on them without telling the
  user. Their old "RL best" is no longer comparable.
- The bar must be on top, unobstructed, unblurred and drawn every frame, including while waiting.
- Never edit the shared Roblox module for one game, and never edit AgentTrainer itself. All
  logic goes in the game's environment script.
- Keep changes inside the user's game project. Don't touch unrelated scripts. If you disable game
  systems for training (round timers, chat, menus), do it in a clearly marked, reversible way
  and say so.

## Files

- `references/reward-design.md`: from wishes to rewards; sizes, ends, inputs, exploit hunt,
  recipes (driving, obby, collecting, combat, survival, browser), reading the curves.
- `references/roblox.md`: module install and API, client vs server rules, characters, vehicles,
  death and respawn, Studio MCP rules, skeleton script.
- `references/porting.md`: module shape, Unity, Unreal, Godot, web and other engine notes; port
  verification.
- `references/protocol.md`: exact bar layout, bytes, schema, CRC, episode timing rules.
- `assets/roblox/AgentTrainerEnv.lua` and `PadTrainer.client.lua`: the Roblox module and a
  complete example. Prefer `/Applications/AgentTrainer.app/Contents/Resources/AgentTrainerEnv.lua`
  when it exists, since it matches the installed app.
- `assets/web/agenttrainer-env.js`: ready-to-use web module (same API).
- `scripts/rlbar.py`: `decode` screenshots, `vector` (port test vector), `render`, `selftest`.
  Pure Python 3.
