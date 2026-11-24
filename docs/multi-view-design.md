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

## Model
- Today each step is `[text][image ×1][thinking][aOut][action]`. With token mode it becomes
  `[text][image main][image view1..k][thinking][aOut][action]`.
- **Shared vision stem** for all views. The stem's flattened output is projected to one token, so
  views at a different resolution need the projection to work at any size: pool the stem's
  feature map to the main view's grid before `proj`, or give each distinct resolution its own
  `proj`. Pick whichever keeps the fused stem fast; the benchmark decides.
- **Extra-view tokens** = `gate_v * (tokenizer(frame_v) + viewEmbedding_v + presentFlag)`, with
  `gate_v` zero-initialised. Adding views to an already-trained model leaves its behaviour
  unchanged at first, and the views fade in as it trains. The Views list stays editable after
  training (unlike other architecture settings).
- **Missing or stale view** gives a black frame with present = 0. Training randomly drops views
  (view dropout) so the model copes.
- **Tiled mode:** the main view stays large; extras go in a strip or corner grid inside the main
  frame, each at its own resolution. No architecture change.
- **Checkpoints** without the new keys load with gates at 0.

## Capture and runtime
- One ScreenCaptureKit stream per view (`SCContentFilter(desktopIndependentWindow:)`). Extra views
  capture at their own small resolution.
- Each decision uses the newest frame of every view (shared host clock). A view with no new frame
  for over 0.5 s counts as missing; the HUD flags it.
- Controls go to the main window only. The pause rule ("target not in front") applies to the main
  window. The RL bar, its blackout and the Elkborn corner mask are main-view only.

## UX
- **Record, Run and RL Training:** under the main window picker, a **Views** card with one row
  per view of the selected model (Record: rows you name), each assigned a window.
- **Identify** flashes a big view label ("REAR") over each assigned window.
- **Window memory:** each view's window is remembered by app + title + position. When ambiguous
  (identical Studio client titles), the app asks instead of guessing.
- **HUD (Run and RL):** a strip of small labelled thumbnails of what each view feeds the model,
  with a warning dot when a view lags or is missing.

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
