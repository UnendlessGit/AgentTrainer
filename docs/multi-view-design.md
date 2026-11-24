# Multi-view ("Eyes") design

Status: agreed design, 2026-11-24. Not built yet; step 1 (capture spike) comes first.

## Goal
The AI can see several windows at once. The **main view** is the window that gets the AI's
keyboard and mouse. It's where the RL data bar lives, and it stays in front. Up to **4 extra
views** are windows the AI only watches, e.g. Roblox clients whose cameras are fixed to the car's
rear and sides. They may be in the background or on another display. Works for Record,
Behaviour Training, Run and RL Training.

## Decisions (user)
- **Views are defined on the model**: Models › Vision & language › Views: Main (fixed) plus up to 4
  named extras ("Rear", "Left", …). Names are identities, like RL input names.
- **Both input modes**, chosen per model:
  - **Token per view** (default): each view is its own image token through the shared vision stem,
    plus a learned view embedding.
  - **Tiled**: views are composed into the one main image (no extra tokens).
- **Each extra view has its own resolution** setting.
- **Up to 4 extras.**
- **Capture spike first** (see Step 1).

## Model (as built)
- Tokens mode: each step is `[text][image main][thinking][view tokens…][aOut][actions]`. View
  tokens count as image-type tokens, so the attention mask rules are unchanged.
- **Shared vision stem** for every view. Each extra view is built like the main image token
  (`proj` from the stem features at its resolution, then a LayerNorm), followed by its own
  zero-initialised `out` layer, plus zero-initialised `label` and `missing` tokens. A new view
  adds exactly nothing at first and switches on as the `out` weights learn.
  - Tried first: a scalar gate. Adam moves a scalar by about lr per step, so the view stayed
    silent; RL learning test went 5% → 9%.
  - Tried second: LayerNorm on the raw stem features with a zero-initialised projection. That
    normalised away global differences such as brightness; RL learning test stuck at 5%.
- Weights are keyed by view id (`view_tokens.<id>.*`): removing or reordering views never mixes
  them up. A view whose resolution changes starts afresh as a whole. Checkpoints without
  views load as before.
- **Missing view** (no picture yet): uses the `missing` token. Behaviour Training drops a view from a
  whole clip 15% of the time.
- **Tiled mode:** `ViewTiling.compose` draws the tiles into the main picture (bottom right) before
  the stem. Same in runtime (`ViewComposer`, on the CPU) and in training (MLX, inside the forward).
- **RoPE uses absolute token positions**, so adding views to an already-trained model shifts token
  spacing. It needs a little more training to adjust (the UI says so); new models are unaffected.
- **RL Training:** new view parts learn with the heads' faster optimizer (like `rl_` parts).

## Capture and runtime
- One ScreenCaptureKit stream per view (`SCContentFilter(desktopIndependentWindow:)`). Extra views
  capture at their own small resolution.
- Each decision uses the newest frame of every view (shared host clock). ScreenCaptureKit only
  delivers changed pictures, so a still view keeps its last frame. A view is missing only before
  its first picture; a stopped stream ends the run. The HUD shows each view's age.
- Controls go to the main window only. The pause rule ("target not in front") applies to the main
  window. In game environments (RL Training, or Run with an RL-trained model) camera views are
  captured at up to 1080 px and any data bar in them is found and blacked out too, since camera
  clients of the same game draw one. The Elkborn corner mask is main-view only.

## UX (revised 2026-11-24, as built)
- **Windows get numbers; models say which numbers they watch.** One shared selection for Record,
  Run and RL Training (`WindowSelection`): the main window (click) plus extra windows 1–4
  (right-click → Extra window n / Remove number / Show numbers on the windows). Any count from 0
  to 4 works everywhere, with no model needed.
- **Tiles:** MAIN or a big number badge in the middle. A number the current model doesn't use is
  dimmed; numbers the model needs that have no window get a warning under the grid. RL Training
  plays in the Run tab's window ("Change window"); its Game panel lists the extra windows the model
  watches.
- **The window list updates itself** while a picker is on screen: a ~2 ms CGWindowList check every
  second (and on app launch/quit/Space change) reloads only when windows appear, close or are
  renamed. Thumbnails: new windows at once, all every 10 s. There are no refresh buttons.
- **Models › Vision & language › Extra windows:** each view has a number badge with a menu.
  "Add" takes the next free number.
- **Memory:** windows are remembered by window id, then app, title and position.
- **Recording** saves every numbered window (`views/w<n>.atview`, `RecordedView.number`). Behaviour
  Training matches a model view to the recording's view with the same number. Older recordings
  match by view id or name.
- **Library:** recordings with extra windows play all views in sync (offset by first-frame host
  time, drift > 0.1 s corrected): an equal grid by default, "One" for a single view, chips to
  show/hide views. Viewing only.

## Storage
- `.atrec`: `video.mov` and `proxy-S.atproxy` stay the main view. Extras go in
  `views/<name>/{frames.bin, proxy-<size>.atproxy, video.mov (optional, small)}`. Old recordings
  are main-only (extras missing).
- Behaviour Training matches recording views to model views by name.
- RL episodes store every view's frames per step.

## Spike results (2026-11-24)
- **Capture** (`--selftest-views <match> <dir> [s]` in the app): 3 Studio play-test clients plus a
  server, stacked, each **100% covered** by other windows and with Studio *not* the active app.
  All kept rendering, at about 35 picture changes/s each (real gameplay frames, RL bar
  included). Minimised and other-Space windows weren't tested: not a supported setup (the user keeps
  camera windows open, just behind others). The Views card should warn if a view's window is
  minimised or off screen.
- **Inference** (`atctl bench --preset tiny|p2p --views N --paced 30 --warm`, measured with the 4
  Studio instances running), mean step latency:
  - Tiny: 9.5 ms (0 extra views) / 13.5 ms (2) / 17.0 ms (4).
  - P2P-150M: 14.4 ms (0) / 20.9 ms (2) / 25.4 ms (4), p99 28.7 ms.
  
  All fit the 33 ms budget at 30 Hz. Each view adds about 2–3 ms, mostly the extra vision pass,
  so batch the extra views' vision into one call. Memory: about 6 MB per view.

## Build order
1. **Spike:**
   - 3 Studio clients captured at once: fully covered, half covered, other display, minimised.
     Do they keep rendering, at what FPS? Does Roblox throttle unfocused clients?
   - Inference cost with 1–5 image tokens at Tiny/Small/P2P-150M.
2. **Core:** model views (tokens, gates, embeddings, both modes, per-view resolution), multi-capture,
   runtime and stepper.
3. **Run:** Views card, Identify, window memory, HUD thumbnails.
4. **RL Training:** episodes with views.
5. **Recording and Behaviour Training:** `.atrec` views, proxies, dataset, view dropout.
