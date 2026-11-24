# Roblox: building the environment

## Contents
1. Install the module
2. Module API
3. Client rules vs server rules
4. Patterns: characters, vehicles, death and respawn, cameras
5. Working through the Roblox Studio MCP
6. Checking it in Studio
7. Skeleton environment script

## 1. Install the module

The module is `AgentTrainerEnv`, a **ModuleScript in ReplicatedStorage**. Its source is this
skill's `assets/roblox/AgentTrainerEnv.lua`.

Never edit the module for one game; put all game logic in the environment script. If the game
already has `ReplicatedStorage.AgentTrainerEnv`, compare it with the skill's copy and replace it
if it differs. The skill's copy is the current one. A complete small example is in `assets/roblox/PadTrainer.client.lua` (walk to a random
pad). Read it before writing a new environment.

The environment script is usually a **LocalScript in StarterPlayer.StarterPlayerScripts**. It
runs once per session, isn't reset on respawn, and sees the local character and camera. Name it
after the task, e.g. `RaceTrainer`.

## 2. Module API (client)

```lua
local Env = require(game:GetService("ReplicatedStorage"):WaitForChild("AgentTrainerEnv"))

Env.defineInputs({                       -- once, at start; order = bar order
    { name = "car.speed", min = -20, max = 120 },
    { name = "track.angle_30", min = -90, max = 90 },
})
Env.onReset(function(episode)            -- runs when AgentTrainer presses F8
    -- put the world back; return this episode's time limit in seconds (or nil)
    return 60
end)
Env.setInput("car.speed", v)             -- any time, as often as you like (usually every Heartbeat)
Env.setInputs({ ["car.speed"] = v, ... })
Env.addReward(0.5)                       -- adds to the running total; ignored unless playing
Env.endEpisode("success")                -- or "failure"; the time limit ends it as "timeout"
Env.setTimeLimit(30)                     -- change the limit mid-episode (rarely needed)
local state, episode, total = Env.state()   -- "waiting" | "playing" | "ended"
Env.configure({ autoStart = true })      -- testing by hand ONLY; remove before training
Env.configure({ cell = 8, showStatus = true })
```

- `onReset` may yield, e.g. to wait for a respawn. AgentTrainer presses F8 again every ~0.8 s
  while it still sees `waiting`, and the module ignores those presses until the reset returns.
  The episode timer starts when it returns. Keep resets quick anyway: every second spent
  resetting is a second not training.
- Gate per-frame rewards on `Env.state() == "playing"` and clear "previous value" trackers
  otherwise, like `lastDistance` in PadTrainer. Otherwise the first delta of an episode
  includes the teleport jump.
- Add the final bonus **before** `endEpisode`.

## 3. Client rules vs server rules

Use **client rules** (everything in the LocalScript) when the reward can be computed on the
client: positions, velocities, touches of local parts, the camera. This is simplest and best for
most training scenes.

Use **server rules** when the truth lives on the server, such as damage, kills, server-validated
checkpoints, round systems or `LoadCharacter` respawns:

```lua
-- LocalScript (client)
local Env = require(game.ReplicatedStorage:WaitForChild("AgentTrainerEnv"))
Env.useServerRules(true)
Env.defineInputs({...})          -- inputs can still be set on the client
-- Script (server)
local Env = require(game.ReplicatedStorage:WaitForChild("AgentTrainerEnv"))
Env.onReset(function(player, episode)
    player:LoadCharacter()       -- may yield; the client waits ("Resetting…")
    return 60                    -- time limit
end)
Env.forPlayer(player):addReward(5)
Env.forPlayer(player):endEpisode("failure")
Env.forPlayer(player):setInput("enemy.health", h)
```

The module creates `ReplicatedStorage.AgentTrainerEnvRemote` itself. Server rewards arrive a few
frames late, which is fine: the bar carries a running total.

## 4. Patterns

**On foot (WASD):** WASD moves relative to the **camera**, so express targets and velocities in the
camera's flat axes:

```lua
local look = workspace.CurrentCamera.CFrame.LookVector
local fwd = Vector3.new(look.X, 0, look.Z); fwd = fwd.Magnitude > 1e-3 and fwd.Unit or Vector3.zAxis
local right = Vector3.new(-fwd.Z, 0, fwd.X)
local off = target.Position - root.Position
Env.setInputs({ ["goal.right"] = off:Dot(right), ["goal.forward"] = off:Dot(fwd), ["goal.up"] = off.Y })
```

If the model doesn't move the mouse, the camera only turns when the game turns it. Reset its
yaw randomly in `onReset` (as PadTrainer does), or lock it, e.g. a fixed follow camera.

**Vehicles (VehicleSeat or custom chassis):**
- Use the car's frame: `seat.CFrame:VectorToObjectSpace(velocity)` gives forward and sideways speed.
- Reset with `model:PivotTo(spawnCFrame)`, then zero `AssemblyLinearVelocity` and
  `AssemblyAngularVelocity` on the root part. Make sure the character is seated: call `seat:Sit(humanoid)`
  on the server if the game seats players server-side.
- Track progress: build an ordered list of waypoints along the centre line, e.g. from
  checkpoint parts or a path folder. Each frame project the car onto the nearest segment to get
  arc length `s`. Reward `(s - lastS) * k`, handling the lap wrap, and give the track angle
  ahead at a few look-ahead distances as inputs.
- Flipped: `seat.CFrame.UpVector.Y < 0.2` for over 1.5 s gives failure.

**Camera clients (extra views):** start a Studio play test with several clients (Test › Clients and
Servers) or several player instances. Give each camera client a LocalScript that fixes its camera
to the car, e.g. rear: `cam.CameraType = Enum.CameraType.Scriptable` and every RenderStep
`cam.CFrame = car:GetPivot() * CFrame.new(0, 6, 14) * CFrame.Angles(-0.2, 0, 0)` (looking forward
from behind). Pick which client is "main" (e.g. by `Players.LocalPlayer.Name`). Only the main
client runs the environment script; camera clients don't need the bar. Assign each camera window
in AgentTrainer by right-clicking it in the window picker and choosing its number (1–4).

**Death and respawn:**
- Prefer **ending the episode before death** (fell below Y, health ≤ 0 → `failure`) and putting
  the character back by teleport in `onReset`, setting `Humanoid.Health = MaxHealth`.
- If the game must really kill and respawn, use server rules with `LoadCharacter` in the
  server's `onReset`. Re-find `HumanoidRootPart` every frame, since the character object changes.
- Connect `Humanoid.Died` to `Env.endEpisode("failure")` through the current character.

**Things that break training:**
- Chat opens on `/` or Return and swallows key presses. Leave those keys out of the model's
  actions, or block them in AgentTrainer's Run settings (the RL view offers this).
- Shift-lock prompts, menus that take focus, tool hotbar number keys and emotes. Disable them for
  the training place, or keep those keys out of the model's actions.
- `autoStart` left on.
- A screen GUI with a higher DisplayOrder covering the bar. The module uses about 2.1e9 but check
  custom loading screens.
- Server-side round systems that reset the world on their own schedule. Turn them off in the
  training place, or tie them into `onReset`.

## 5. Working through the Roblox Studio MCP

- Make edits in **Edit mode**, not during a play test. Use `multi_edit` or `execute_luau` to create
  scripts. Read existing scripts with `script_read` or `script_grep` to find hooks (checkpoints,
  damage, finish lines).
- **Large sources** (the ~13 KB module): one big `multi_edit` or `Source` write can time out and
  leave an **empty script**. Instead:
  1. stage the text in StringValues under ~8 KB each with several `execute_luau` calls;
  2. join them into `Source` in one more call;
  3. delete the StringValues;
  4. verify by comparing `#Source` with the file's byte count. A djb2 hash is a stronger check.
- **Never `require(AgentTrainerEnv)` from `execute_luau` during play.** It creates a second module
  instance with its own second bar, which corrupts reading. Stop and restart the play test if
  that happened.
- Test with `start_stop_play` (Play, not Run, so a character exists) and read
  `get_console_output` for errors and your debug prints.
- In Studio play tests F8 reaches the game. If Studio has F8 bound to something, AgentTrainer
  can't start episodes: check that pressing F8 by hand in the play window starts one.

## 6. Checking it in Studio

1. Temporarily add `Env.configure({ autoStart = true })` and debug prints of each episode's
   total in an `endEpisode` wrapper. Play-test, then walk or drive by hand and
   watch the totals for doing nothing, doing it well and doing it badly (reward-design.md §6).
   **Remove autoStart afterwards.**
2. With the play test running and its window visible, screenshot and decode:
   `screencapture -x shot.png` (whole screen; the terminal needs Screen Recording permission).
   Then run `python3 <skill>/scripts/rlbar.py decode shot.png`. Take 3–5 shots about 0.3 s apart to
   see the input names. The MCP `screen_capture` image is fine for a visual check of the bar
   but can't be decoded from a file.
3. The final check is the user's: AgentTrainer › Training › RL Training with the Studio window
   chosen in the Run tab. The **Game** panel shows "Connected" and every input with its live value.

## 7. Skeleton environment script

```lua
-- StarterPlayer.StarterPlayerScripts.<Task>Trainer (LocalScript)
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local Env = require(game:GetService("ReplicatedStorage"):WaitForChild("AgentTrainerEnv"))
local player = Players.LocalPlayer
local rng = Random.new()

Env.defineInputs({
    { name = "goal.right", min = -80, max = 80 },
    { name = "goal.forward", min = -80, max = 80 },
    { name = "goal.distance", min = 0, max = 120 },
    { name = "self.speed", min = 0, max = 40 },
})

local last = nil          -- previous-frame trackers, cleared on reset
local stuckFor = 0

Env.onReset(function(episode)
    -- 1. put everything back (teleport, velocities, health, items, opponents, camera)
    -- 2. randomise the start/goal
    last, stuckFor = nil, 0
    return 45             -- time limit, seconds
end)

RunService.Heartbeat:Connect(function(dt)
    local char = player.Character
    local root = char and char:FindFirstChild("HumanoidRootPart")
    if not root then return end
    -- inputs every frame (also while waiting)
    -- Env.setInputs({...})
    if Env.state() ~= "playing" then last = nil; return end
    -- dense progress: Env.addReward((last - now) * k)
    -- time cost: Env.addReward(-0.02 * dt)
    -- stuck: if progress < tiny then stuckFor += dt else stuckFor = 0 end
    --        if stuckFor > 6 then Env.addReward(-1); Env.endEpisode("failure") end
    -- goal:  Env.addReward(10); Env.endEpisode("success")
end)
```
