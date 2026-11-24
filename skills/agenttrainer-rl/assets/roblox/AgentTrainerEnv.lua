--[[
AgentTrainerEnv: turns any Roblox game into a reinforcement-learning environment for AgentTrainer.

Put this ModuleScript in ReplicatedStorage. The game decides everything about learning: what is
rewarded, when an episode ends, how long it may last and what extra inputs the AI gets. This
module only shows it to AgentTrainer, through a black and white data bar along the bottom of the
screen (AgentTrainer blacks the bar out before the AI sees the picture).

Client (LocalScript):

	local Env = require(game.ReplicatedStorage.AgentTrainerEnv)
	Env.defineInputs({
		{ name = "pad.right", min = -60, max = 60 },
		{ name = "pad.forward", min = -60, max = 60 },
	})
	Env.onReset(function(episode)
		-- put the world back for a new episode; return its time limit in seconds (or nil)
		return 30
	end)
	Env.setInput("pad.right", 12.5)   -- any time, as often as you like
	Env.addReward(1)                  -- any time; rewards add up
	Env.endEpisode("success")         -- or "failure"; running out of time ends it as "timeout"

Server (Script), for games whose rules run on the server:

	local Env = require(game.ReplicatedStorage.AgentTrainerEnv)
	Env.onReset(function(player, episode) ... return 30 end)
	Env.forPlayer(player):addReward(5)
	Env.forPlayer(player):endEpisode("failure")
	Env.forPlayer(player):setInput("speed", 42)

Episodes: the game waits (state "waiting") until AgentTrainer presses the go key (F8), which gives
it time to update the AI between episodes. Then onReset runs, the episode plays until the game
ends it or its time runs out, it shows "ended" briefly and waits again. For testing by hand,
press F8 yourself or call Env.configure({ autoStart = true }).

Bar layout (must match AgentTrainer's RLBar.swift): a clock row of alternating cells (odd count,
white first), data rows below it filled most significant bit first with the frame bytes, a black
margin of one cell above and two below. Frame bytes, little endian:
	0 sync 0xA | version   1 state<<6 | reason<<4   2-3 frame   4-5 episode
	6-7 time left (0.1 s)  8-9 time limit (0.1 s)   10-13 reward so far (float32)
	14-15 input count      16-17 schema hash        18-19 chunk index   20-21 chunk count
	22-45 schema chunk     then int16 per input     then CRC-16/CCITT-FALSE
]]

local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local UserInputService = game:GetService("UserInputService")
local ReplicatedStorage = game:GetService("ReplicatedStorage")

local Env = {}

local VERSION = 1
local HEADER = 46
local CHUNK = 24
local NONE16 = 0xFFFF
local STATE = { waiting = 0, playing = 1, ended = 2 }
local REASON = { none = 0, success = 1, failure = 2, timeout = 3 }

local config = {
	cell = 8, -- cell size in GUI pixels (points); 6 or more stays readable at most window sizes
	goKey = Enum.KeyCode.F8,
	autoStart = false, -- start the next episode by itself (testing without AgentTrainer)
	endHold = 0.35, -- seconds the "ended" state stays on screen before waiting
	showStatus = true, -- a small hint while waiting (never visible during an episode)
}

-- MARK: Bytes

local function crc16(buf, length)
	local crc = 0xFFFF
	for i = 0, length - 1 do
		crc = bit32.bxor(crc, bit32.lshift(buffer.readu8(buf, i), 8))
		for _ = 1, 8 do
			if bit32.band(crc, 0x8000) ~= 0 then
				crc = bit32.band(bit32.bxor(bit32.lshift(crc, 1), 0x1021), 0xFFFF)
			else
				crc = bit32.band(bit32.lshift(crc, 1), 0xFFFF)
			end
		end
	end
	return crc
end

local function tenths(seconds)
	if seconds == nil then
		return NONE16
	end
	return math.clamp(math.round(seconds * 10), 0, 65534)
end

-- MARK: Remote (server rules)

local REMOTE_NAME = "AgentTrainerEnvRemote"
local function remote()
	local r = ReplicatedStorage:FindFirstChild(REMOTE_NAME)
	if r == nil and RunService:IsServer() then
		r = Instance.new("RemoteEvent")
		r.Name = REMOTE_NAME
		r.Parent = ReplicatedStorage
	end
	return r or ReplicatedStorage:WaitForChild(REMOTE_NAME, 10)
end

if RunService:IsServer() then
	-- MARK: Server side
	local resetHandler = nil
	local channel = remote()

	function Env.onReset(fn)
		resetHandler = fn
	end

	function Env.forPlayer(player)
		local proxy = {}
		local function send(...)
			channel:FireClient(player, ...)
		end
		function proxy:addReward(amount, reason) send("reward", amount, reason) end
		function proxy:endEpisode(reason) send("end", reason) end
		function proxy:setInput(name, value) send("input", name, value) end
		function proxy:setInputs(values) send("inputs", values) end
		function proxy:setTimeLimit(seconds) send("limit", seconds) end
		function proxy:defineInputs(list) send("define", list) end
		return proxy
	end

	channel.OnServerEvent:Connect(function(player, kind, episode)
		if kind == "reset" and resetHandler then
			local limit = resetHandler(player, episode)
			channel:FireClient(player, "resetDone", episode, limit)
		end
	end)

	return Env
end

-- MARK: Client side

local inputs = {} -- { {name, min, max} } in bar order
local index = {} -- name -> position
local values = {} -- position -> raw value
local schemaBytes = buffer.create(0)
local schemaHash = 0
local chunkCount = 0

local state = STATE.waiting
local reason = REASON.none
local episode = 0
local reward = 0
local limit = nil
local started = 0
local endedAt = 0
local frameCounter = 0
local localReset = nil
local serverRules = false
local waitingForServer = false
local resetting = false -- a local onReset is running (it may yield)

local function rebuildSchema()
	local size = 6
	for _, i in ipairs(inputs) do
		size += 1 + math.min(#i.name, 255) + 8
	end
	local b = buffer.create(size)
	buffer.writestring(b, 0, "ATS1")
	buffer.writeu16(b, 4, #inputs)
	local p = 6
	for _, i in ipairs(inputs) do
		local name = string.sub(i.name, 1, 255)
		buffer.writeu8(b, p, #name)
		buffer.writestring(b, p + 1, name)
		p += 1 + #name
		buffer.writef32(b, p, i.min)
		buffer.writef32(b, p + 4, i.max)
		p += 8
	end
	schemaBytes = b
	schemaHash = crc16(b, size)
	chunkCount = math.max(1, math.ceil(size / CHUNK))
end

--- Declares the inputs the AI gets, in order. Each value is sent scaled from [min, max]
--- (values outside are clipped, so choose ranges that cover what really happens).
function Env.defineInputs(list)
	inputs, index, values = {}, {}, {}
	for k, spec in ipairs(list) do
		local lo, hi = spec.min or -1, spec.max or 1
		if hi <= lo then
			hi = lo + 1
		end
		inputs[k] = { name = tostring(spec.name), min = lo, max = hi }
		index[inputs[k].name] = k
		values[k] = spec.value or (lo + hi) / 2
	end
	rebuildSchema()
	Env._layoutDirty = true
end

function Env.setInput(name, value)
	local k = index[name]
	if k then
		values[k] = value
	end
end

function Env.setInputs(t)
	for name, value in pairs(t) do
		Env.setInput(name, value)
	end
end

function Env.addReward(amount, _reason)
	if state == STATE.playing and type(amount) == "number" and amount == amount then
		reward += amount
	end
end

function Env.setTimeLimit(seconds)
	if state == STATE.playing then
		limit = seconds
		started = os.clock()
	else
		limit = seconds
	end
end

function Env.endEpisode(why)
	if state ~= STATE.playing then
		return
	end
	state = STATE.ended
	reason = REASON[why] or REASON.failure
	endedAt = os.clock()
end

function Env.configure(options)
	for k, v in pairs(options) do
		config[k] = v
	end
	Env._layoutDirty = true
end

--- The game's reset for a new episode: fn(episode) puts the world back and returns the time limit.
function Env.onReset(fn)
	localReset = fn
end

function Env.state()
	return ({ [0] = "waiting", "playing", "ended" })[state], episode, reward
end

local function begin()
	episode = (episode + 1) % 65536
	reward = 0
	reason = REASON.none
	if serverRules then
		waitingForServer = true
		remote():FireServer("reset", episode)
		return
	end
	-- onReset may yield (e.g. waiting for a respawn). AgentTrainer presses the go key again while
	-- it still sees "waiting", so further presses are ignored until the reset is done.
	resetting = true
	local ok, l = pcall(function()
		return localReset and localReset(episode)
	end)
	resetting = false
	if not ok then
		warn("AgentTrainerEnv: onReset failed: " .. tostring(l))
		l = nil
	end
	limit = l or limit
	started = os.clock()
	state = STATE.playing
end

local function go()
	if state == STATE.waiting and not waitingForServer and not resetting then
		begin()
	end
end

UserInputService.InputBegan:Connect(function(input)
	if input.KeyCode == config.goKey then
		go()
	end
end)

task.spawn(function()
	local r = remote()
	if not r then
		return
	end
	r.OnClientEvent:Connect(function(kind, a, b)
		if kind == "reward" then
			Env.addReward(a, b)
		elseif kind == "end" then
			Env.endEpisode(a)
		elseif kind == "input" then
			Env.setInput(a, b)
		elseif kind == "inputs" then
			Env.setInputs(a)
		elseif kind == "limit" then
			Env.setTimeLimit(a)
		elseif kind == "define" then
			Env.defineInputs(a)
		elseif kind == "resetDone" and a == episode then
			waitingForServer = false
			limit = b or limit
			started = os.clock()
			state = STATE.playing
		end
	end)
end)

--- Server rules: episodes reset through the server's Env.onReset instead of a local one.
function Env.useServerRules(on)
	serverRules = on ~= false
end

-- MARK: Drawing

local gui, cells, bits, status
local columns, rows = 0, 0
local WHITE, BLACK = Color3.new(1, 1, 1), Color3.new(0, 0, 0)

local function frameBytes()
	return HEADER + 2 * #inputs + 2
end

local function layout()
	local player = Players.LocalPlayer
	if not player then
		return
	end
	if not gui then
		gui = Instance.new("ScreenGui")
		gui.Name = "AgentTrainerBar"
		gui.IgnoreGuiInset = true
		gui.ResetOnSpawn = false
		gui.DisplayOrder = 2147483000
		gui.ZIndexBehavior = Enum.ZIndexBehavior.Sibling
		gui.Parent = player:WaitForChild("PlayerGui")
	end
	gui:ClearAllChildren()
	local size = gui.AbsoluteSize
	local c = config.cell
	columns = math.floor(size.X / c) - 2
	if columns % 2 == 0 then
		columns -= 1
	end
	columns = math.max(31, columns)
	rows = math.ceil(frameBytes() * 8 / columns)
	local height = (rows + 4) * c
	local x0 = math.floor((size.X - columns * c) / 2)

	local back = Instance.new("Frame")
	back.Name = "Bar"
	back.BackgroundColor3 = BLACK
	back.BorderSizePixel = 0
	back.Size = UDim2.new(1, 0, 0, height)
	back.Position = UDim2.new(0, 0, 1, -height)
	back.Parent = gui

	local function cell(col, row, white)
		local f = Instance.new("Frame")
		f.BorderSizePixel = 0
		f.BackgroundColor3 = white and WHITE or BLACK
		f.Size = UDim2.fromOffset(c, c)
		f.Position = UDim2.fromOffset(x0 + col * c, (row + 1) * c)
		f.Parent = back
		return f
	end
	for col = 0, columns - 1 do
		cell(col, 0, col % 2 == 0)
	end
	cells, bits = {}, {}
	for i = 0, rows * columns - 1 do
		cells[i] = cell(i % columns, 1 + i // columns, false)
		bits[i] = false
	end

	status = Instance.new("TextLabel")
	status.Name = "Status"
	status.BackgroundTransparency = 1
	status.TextColor3 = Color3.fromRGB(200, 200, 200)
	status.Font = Enum.Font.GothamMedium
	status.TextSize = 14
	status.Size = UDim2.new(1, 0, 0, 20)
	status.Position = UDim2.new(0, 0, 1, -height - 26)
	status.Parent = gui
	Env._layoutDirty = false
end

local lastSize = nil

local function render()
	if not gui or Env._layoutDirty or gui.AbsoluteSize ~= lastSize then
		layout()
		if not gui then
			return
		end
		lastSize = gui.AbsoluteSize
	end
	local now = os.clock()
	local timeLeft = nil
	if state == STATE.playing and limit then
		timeLeft = math.max(0, limit - (now - started))
		if timeLeft <= 0 then
			Env.endEpisode("timeout")
			reason = REASON.timeout
		end
	end
	if state == STATE.ended and now - endedAt >= config.endHold then
		state = STATE.waiting
		if config.autoStart then
			go()
		end
	end
	frameCounter = (frameCounter + 1) % 65536

	local n = #inputs
	local total = frameBytes()
	local b = buffer.create(total)
	buffer.writeu8(b, 0, 0xA0 + VERSION)
	buffer.writeu8(b, 1, state * 64 + reason * 16)
	buffer.writeu16(b, 2, frameCounter)
	buffer.writeu16(b, 4, episode)
	buffer.writeu16(b, 6, state == STATE.playing and tenths(timeLeft) or tenths(limit and 0 or nil))
	buffer.writeu16(b, 8, tenths(limit))
	buffer.writef32(b, 10, reward)
	buffer.writeu16(b, 14, n)
	buffer.writeu16(b, 16, schemaHash)
	local chunkIndex = frameCounter % chunkCount
	buffer.writeu16(b, 18, chunkIndex)
	buffer.writeu16(b, 20, chunkCount)
	local from = chunkIndex * CHUNK
	local schemaSize = buffer.len(schemaBytes)
	for k = 0, CHUNK - 1 do
		if from + k < schemaSize then
			buffer.writeu8(b, 22 + k, buffer.readu8(schemaBytes, from + k))
		end
	end
	for k = 1, n do
		local spec = inputs[k]
		local v = values[k]
		if type(v) ~= "number" or v ~= v then
			v = (spec.min + spec.max) / 2
		end
		local s = math.clamp((v - spec.min) / (spec.max - spec.min) * 2 - 1, -1, 1)
		buffer.writei16(b, HEADER + 2 * (k - 1), math.round(s * 32767))
	end
	local crc = crc16(b, total - 2)
	buffer.writeu16(b, total - 2, crc)

	-- bytes -> cells (only the ones that changed)
	local count = rows * columns
	for i = 0, count - 1 do
		local byte = i // 8
		local on = false
		if byte < total then
			on = bit32.extract(buffer.readu8(b, byte), 7 - i % 8) == 1
		end
		if bits[i] ~= on then
			bits[i] = on
			cells[i].BackgroundColor3 = on and WHITE or BLACK
		end
	end

	if status then
		status.Visible = config.showStatus and state == STATE.waiting
		status.Text = (waitingForServer or resetting) and "Resetting…" or ("Waiting for AgentTrainer · " .. config.goKey.Name .. " starts an episode")
	end
end

if RunService:IsClient() then
	rebuildSchema()
	RunService:BindToRenderStep("AgentTrainerBar", Enum.RenderPriority.Last.Value + 1, render)
end

return Env
