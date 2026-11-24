--[[
PadTrainer: a small AgentTrainer environment to check the whole reinforcement-learning loop.
The character must walk (or jump) to a green pad placed at random around the spawn.

LocalScript in StarterPlayer.StarterPlayerScripts. Needs ReplicatedStorage.AgentTrainerEnv and a
part Workspace.RLPadScene.TargetPad (anchored, no collision).

Inputs (relative to the camera, because WASD moves relative to the camera):
	pad.right, pad.forward   where the pad is, in studs
	pad.distance             how far it is
	vel.right, vel.forward   how fast the character moves
	vel.up                   jumping / falling
Rewards: getting closer (+0.1 per stud), a small cost per second, +10 for reaching the pad,
-5 for falling off. The time limit grows with the distance to the pad (each episode differs).
]]

local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local Env = require(game:GetService("ReplicatedStorage"):WaitForChild("AgentTrainerEnv"))

local player = Players.LocalPlayer
local pad = workspace:WaitForChild("RLPadScene"):WaitForChild("TargetPad")
local SPAWN = Vector3.new(0, 4, 0)
local RADIUS = 40 -- the pad lands 12-40 studs away
local REACH = 4.5 -- studs from the pad's centre that count as reaching it

Env.defineInputs({
	{ name = "pad.right", min = -60, max = 60 },
	{ name = "pad.forward", min = -60, max = 60 },
	{ name = "pad.distance", min = 0, max = 80 },
	{ name = "vel.right", min = -24, max = 24 },
	{ name = "vel.forward", min = -24, max = 24 },
	{ name = "vel.up", min = -60, max = 60 },
})

local rng = Random.new()
local lastDistance = nil

local function root()
	local c = player.Character
	return c and c:FindFirstChild("HumanoidRootPart")
end

Env.onReset(function(episode)
	local r = root()
	if r then
		r.AssemblyLinearVelocity = Vector3.zero
		r.CFrame = CFrame.new(SPAWN) * CFrame.Angles(0, rng:NextNumber(0, 2 * math.pi), 0)
	end
	local angle = rng:NextNumber(0, 2 * math.pi)
	local distance = rng:NextNumber(12, RADIUS)
	pad.Position = Vector3.new(math.cos(angle) * distance, 0.6, math.sin(angle) * distance)
	lastDistance = nil
	-- longer walks get more time: 6 s plus a quarter second per stud
	return 6 + distance * 0.25
end)

RunService.Heartbeat:Connect(function(dt)
	local r = root()
	local cam = workspace.CurrentCamera
	if not r or not cam then
		return
	end
	-- the camera's flat right/forward axes
	local look = cam.CFrame.LookVector
	local forward = Vector3.new(look.X, 0, look.Z)
	forward = forward.Magnitude > 1e-3 and forward.Unit or Vector3.new(0, 0, -1)
	local right = Vector3.new(-forward.Z, 0, forward.X)
	local offset = pad.Position - r.Position
	local flat = Vector3.new(offset.X, 0, offset.Z)
	local vel = r.AssemblyLinearVelocity
	Env.setInputs({
		["pad.right"] = flat:Dot(right),
		["pad.forward"] = flat:Dot(forward),
		["pad.distance"] = flat.Magnitude,
		["vel.right"] = vel:Dot(right),
		["vel.forward"] = vel:Dot(forward),
		["vel.up"] = vel.Y,
	})

	local state = Env.state()
	if state ~= "playing" then
		lastDistance = nil
		return
	end
	local d = flat.Magnitude
	if lastDistance then
		Env.addReward((lastDistance - d) * 0.1)
	end
	lastDistance = d
	Env.addReward(-0.05 * dt)
	if d < REACH and math.abs(offset.Y) < 6 then
		Env.addReward(10)
		Env.endEpisode("success")
	elseif r.Position.Y < -20 then
		Env.addReward(-5)
		Env.endEpisode("failure")
	end
end)
