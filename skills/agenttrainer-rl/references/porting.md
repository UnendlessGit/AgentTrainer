# Any other engine: porting the environment module

Roblox has a ready module (references/roblox.md) and web pages have one too
(`assets/web/agenttrainer-env.js`, tested in a browser). For anything else (Unity, Unreal,
Godot, Defold, pygame, LÖVE, a native app), write a small module **in the game's own language**
with the same API, following `references/protocol.md`. Use the Lua or JS module as the line-by-line
reference. Both are under 500 lines, and most of that is drawing.

## Contents
1. The module's shape
2. Engine notes: Unity, Unreal, Godot, web, others
3. Verify the port

## 1. The module's shape

```
state: waiting | playing | ended      reason: none | success | failure | timeout
episode, reward (running total), limit, started, endedAt, frameCounter
inputs [{name,min,max}], values[], schemaBytes, schemaHash, sliceCount

defineInputs(list)    rebuild the schema bytes, hash and slice count
setInput(name, v)     store a raw value
addReward(x)          only if playing and x is finite: reward += x
endEpisode(why)       only if playing: state = ended, reason = why (default failure), endedAt = now
onReset(fn)           fn(episode) -> time limit seconds | null
on go key (F8) pressed while waiting and not already resetting:
    episode += 1 (wrap 65536); reward = 0; reason = none
    resetting = true; limit = fn(episode) ?? limit (may take a while); resetting = false
    started = now; state = playing

every rendered frame, after game logic, on top of everything:
    if playing and limit: timeLeft = max(0, limit - (now - started)); if 0 → endEpisode(timeout)
    if ended and now - endedAt >= 0.35 s: state = waiting   (keep `reason` until the next go)
    frameCounter += 1 (wrap 65536)
    bytes = encode(...)                      (protocol.md §2)
    draw clock row + data cells             (protocol.md §1)
```

Use **unscaled, real time** for the time limit and end hold: wall clock or the engine's real
delta. Use game time for rewards that scale with `dt`. If the game uses slow motion or pauses, the
time limit should still run in real time. AgentTrainer plays in real time.

## 2. Engine notes

### Unity (C#)
- Draw on a **Screen Space – Overlay** Canvas with the highest sort order and `pixelPerfect` on.
  It renders after the camera's post-processing, so URP/HDRP volumes, bloom and tonemapping
  don't touch it.
- Simplest: a `RawImage` stretched across the bottom showing a small `Texture2D` with one texel
  per cell (`filterMode = FilterMode.Point`, `wrapMode = Clamp`, no mipmaps), written with
  `SetPixels32` and `Apply()` each frame. Size the RawImage to `columns*cell × (rows+4)*cell`
  screen pixels, using `Screen.width` (pixels, not canvas units). Set the CanvasScaler to
  *Constant Pixel Size* for this canvas.
- The colour space doesn't matter for pure black and white. Keep the image's colour white, alpha 1.
- F8: `Input.GetKeyDown(KeyCode.F8)` or `Keyboard.current.f8Key.wasPressedThisFrame` (Input System).
  In the Editor, test in a **Game view at 1x scale**. The Game view's scale slider and
  "Low Resolution Aspect Ratios" blur cells. A standalone build is the most reliable.
- Run in `LateUpdate` (or `Canvas.willRenderCanvases`) so the frame shows this frame's rewards.
  Use `Time.unscaledTime` for limits.

### Unreal (C++ or Blueprint)
- Draw in a **UMG widget** added to the viewport with a very high Z-order, or in an `AHUD::DrawHUD`
  with `DrawRect` per cell. Both draw after the post-process tonemapper. Use DPI scale 1 for this
  widget, or compute cell positions in physical pixels (`GetViewportSize`).
- Avoid widget render transforms and fractional positions; snap cells to whole pixels.
- **F8 conflicts in the editor**: in Play-In-Editor, F8 ejects from the player controller.
  Train in **Standalone Game** or a packaged build, or rebind the editor's Eject shortcut.
- Real time: `FPlatformTime::Seconds()` or the world's real time seconds.

### Godot (GDScript or C#)
- `CanvasLayer` with `layer = 128`, holding a `TextureRect` or a custom `_draw()` with `draw_rect`.
  Set `texture_filter = TEXTURE_FILTER_NEAREST`. CanvasLayers aren't affected by
  `WorldEnvironment` glow or tonemapping.
- With stretch mode `canvas_items` the UI is scaled, so compute sizes in window pixels
  (`get_window().size`), or put the bar in its own layer with `follow_viewport_enabled = false`.
- F8: `Input.is_key_pressed(KEY_F8)` edge-detected, or `_input` with `event.keycode == KEY_F8`.
  The Godot editor's F8 *stops the running project* in some versions. Test exported builds, or
  change that shortcut.

### Web (canvas, DOM, Phaser, Three.js, Pixi…)
- Use `assets/web/agenttrainer-env.js` as is: copy it into the game and `create()` once. It draws a
  fixed canvas over the page in device pixels with smoothing off.
- If the game itself is a fullscreen `<canvas>` with CSS filters or transforms, keep the bar's
  canvas outside it, as the module does.
- Make sure the page doesn't use F8 itself. Browser devtools use F8 only while paused in the
  debugger.
- AgentTrainer captures the browser window, so the browser must stay at 100% zoom or the cells
  rescale. The module uses `devicePixelRatio`, which tracks zoom, so mild zoom is fine.

### Anything else (pygame, LÖVE, SDL, native)
- Draw filled rectangles last in the frame, after any shader or post pass, at integer pixel positions.
- Read F8 from the same input system the game uses for its controls.

## 3. Verify the port

1. **Bytes:** call your encoder with the reference frame from `python3 scripts/rlbar.py vector`
   (state playing, counter 7, episode 3, time left 12.5 of 30, reward 1.5, the three inputs and
   values). Compare the hex dump.
2. **Pixels:** run the game windowed and take 3–5 screenshots ~0.3 s apart
   (`screencapture -x shot1.png`, needs Screen Recording permission for the terminal, or have
   the user take them). Then run `python3 scripts/rlbar.py decode shot*.png`. Expect
   "bar found", the right state and episode, your input names and live values.
3. **Episodes:** with `autoStart` on, play by hand. Episodes should cycle playing → ended → waiting →
   playing, with the episode number rising and the reward resetting. Turn `autoStart` off and
   check that F8 starts an episode.
4. **AgentTrainer:** choose the game's window in the Run tab, open Training › RL Training and
   press Start. The Game panel should say "Connected" and list the inputs.
