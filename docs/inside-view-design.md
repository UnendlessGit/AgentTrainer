# AI inside view: design

Status: built in 1.8.0 (2026-11-24).

Measured: Slow Roads (5M), live, 30 decisions/s in every mode. Extra time per update: off 2.6 ms,
encoding 3.4 ms, decision 15 ms, per action ~4–15 ms (one action per update, in turn). P2P-150M:
decision about 30 ms per update (a backward pass costs ~2 steps), so Calm is recommended there.
Library: 100 inside views over 10 s in 8 s; occlusion 2–3 s per moment. Mind map: 3,100 states from
45 recordings in under 2 minutes (5M model).

## What it shows
1. **Where it's looking:** a heatmap over the AI's view (the stem's grid: 12×12 at 192 px,
   16×16 at 256), smoothed over a few frames. Two methods, switchable:
   - **Decision (default):** gradient × activation (Grad-CAM style) on the stem's last feature map
     for the action the model just chose. It costs one small backward pass through the current
     step (the cached memory is held constant), run every 3rd decision (~10 Hz).
   - **Encoding (free):** how strongly each grid cell feeds the image token (the norm of each
     cell's share of `vision.proj`). Forward only, every decision.
2. **What it's about to do:** probability bars for the top keys and pointer events, a mouse
   direction arrow with an uncertainty cone (from the x/y bin distributions), and confidence
   (1 − normalised entropy). The compiled decoder returns its per-slot softmax next to the samples.
3. **What it remembers:** a strip over the last ~10 s showing how much the `a_out` token's
   attention (all layers, all heads, the current step only) falls on each past step. This is
   computed from the cached keys and the step's query, outside the fused kernel, at about 10 Hz.
   It's shown as bars under small thumbnails of those moments.

4. **Per-action heatmaps:** one decision heatmap per candidate action (the top 3–4 keys or
   pointer events plus mouse left/right/up/down), each in its own colour, blended into one map
   with a legend. Example: red where it's pushed to steer right, blue to steer left, green to
   accelerate. It needs one backward pass per action, so it runs live at a lower rate (~3–5 Hz)
   and at full detail in the Library.
5. **Occlusion test (Library only):** blank one grid cell at a time (144 at 192 px) with a neutral
   grey patch, re-run the step and measure how much the chosen action's probability drops. This
   is the most trustworthy "what it relies on" map; shown next to the gradient heatmap to check it.
6. **Mind map (Library + live):** a 2D map of the model's internal situations.
   - **Build** (a button, per model): run the model over clips of its training recordings,
     collect the `a_out` states, project them to 2D with PCA (whitened, robust to outliers), and
     colour each point by what was happening: the instruction label if there is one, otherwise
     the dominant action. Saved in the model package (`mindmap.json`: the projection and a
     downsampled point cloud).
   - **Live:** the current `a_out` is projected each step; a dot with a short trail moves over
     the cloud.
   - **Library:** the dot follows the scrubbed moment.
   - Rebuild after training (the app says when the map is older than the weights).

Not now: decision path, ghost actions, surprise graph, memory-by-layer, feature detectors (cheap to
add later). Also not now: camera reliance bars and the expected-reward meter (could reuse the same machinery later).

## Where
- **Run HUD:** a new "Inside the model" option (off by default) next to "What the model sees". It
  expands the vision section: the heatmap overlaid on the AI view, intent bars, the memory strip.
  Run's stats show the extra cost.
- **Library › Compare with a model:** the same three views per moment while scrubbing, at full
  detail (not live, so the decision heatmap can run on every step).

## Build notes
- `PolicyStepper` gains an optional `insight` mode that returns probabilities, attention over the
  memory, and stem features plus the gradient for the heatmap. Off = today's compiled path,
  unchanged.
- `AgentRuntime` publishes an `Insight` snapshot (heatmap grid, intents, memory weights) a few
  times a second, like `onVision`.
- `ReplayInspector` stores the same per step for the Library.
- Tests: the heatmap is shape-correct and highest where a synthetic clue sits; the probabilities
  match `returnLogits`; the attention weights sum to 1 and match a reference softmax.
