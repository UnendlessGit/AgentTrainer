# Overnight revamp log (2026-12-14 → 15)

Working autonomously (user approved everything, asleep ~10 h). Branch: `model-revamp`.
Each entry: what was done, how it was checked, what's left. Newest last.

## Plan for the night
1. Commit Phases 2+3 (+ Phase 1 defaults).
2. Phase 3 polish: ViT inside-view heatmaps; encoder fine-tune ("Best") mode; aspect-correct 16:9 frames; encoder speed bench.
3. Decide Hands/Eyes defaults from the comparison runs (scratchpad abl/results.txt: big-/p2-/p3- lines); measure new parts.
4. Phase 5a: start a model from another model (base model across games).
5. Phase 4: offline improvement from rewards (RECAP-style advantage conditioning), correction weight.
6. Phase 5b/c: flow-matching mouse head; IDM pseudo-labels for input-less videos.
7. Memory window (foveated) option, RL for plan models, polish.
8. Full tests, review agents, install, UI snapshots, docs, summary.

## Facts to remember
- Experiments: /private/tmp/claude-501/s/993095921914/scratchpad (abl/results.txt, phase2.log, phase3.log). Launch detached with `python3 -I launch.py <log> zsh <script>` there. Frozen atctl copies bin/ bin2/ bin3/ bin4/.
- Demos: arena/{jump60,drive60} = 60 × 1 min (seeds 1000+); exams use seeds 50000+.
- Never `pgrep -f` a string that the waiting shell's own command line contains.
- Never copy a new atctl over one that's running (macOS kills/hangs it: code signature). Each build gets a fresh bin folder.
- At most 2 training jobs at once (4 made each run > 25 min).
- Each training/exam run must stay < 30 min.

## Log
- 20:55 Committed Phases 2+3 + defaults (43d3f43). Package builds; all unit tests pass except InputReplayer timing (CPU load, to re-check idle).

## 21:25: 16:9 pictures, review fixes, plans diagnosis, starting from another model

- **16:9 pictures** through the whole pipeline: resizer, proxies (in Cache, never in recordings), augmentation kernels, datasets, all tokenizers, both ViT position tables, inside-view grids (rows × columns), RL episodes, Run, arena, replay, mind map, tiled views. Models › Vision › Picture shape (Square / 16:9); the size picker shows real dimensions.
- **Pooling fix**: ViT regions are now even (⌊i·n/4⌋ bounds); the old padded pooling would divide by zero on a 9-row (16:9) grid and under-weighted edges at 14 × 14. Feature cache version 2 (old caches rebuild).
- **Review findings fixed** (agent review of 43d3f43): plan history was one look stale in training vs Run; DINOv2 at 168/280 crashed; replay warm-up ignored looks; cached features lacked the absolute-pointer marker (now: no cache for those models or tiled views); corrections recording drove plan models every step; ViT encoder now stays fp32 in Run (as the cache); encoder loaded once per model, not on every swap; RL loads and freezes pretrained eyes; Clear Cache disabled while training/exams run; training stops with a clear error if clip loads keep failing; look-rate picker shows 1/s; speed check uses the look rate; 9 tokens with ViT means 4 everywhere.
- **Plans diagnosis**: with a look every 0.1 s, plans scored 10–29% (Jump/Drive) vs Classic 27–92%. Probe (`AT_PLAN_PROBE=1 atctl benchmark --dir …`): the plan head learns each key's base rate (W held 10.7%, predicted 10.9%) but never > 50%: the arena experts tap keys for ~0.1 s, so one frame per 0.1 s can't time the taps. Testing plans with a look every act step.
- **Start from another model** (Phase 5): Models › Overview › Starting point › Another model (+ checkpoint, "Use its shape"); `atctl train --start-from`. Same-shape weights copied; per-key rows (heads, embeddings, plan outputs, plan summary) matched by key name.
- **Inside view for pretrained eyes**: decision, per-action, encoding and occlusion maps over the full patch grid (e.g. 16 × 16, 9 × 16 wide).

## 22:10: the pretrained-eyes results were invalid: arena videos ran ~5 frames ahead

- DINOv3 eyes played terribly (Jump 1%, Drive 11%) with good offline key F1 (0.70–0.83): the classic sign of training on frames from the future. `atctl proxy-check` (new) rebuilds a recording's proxy from its video and finds which frame matches: arena recordings' videos were ~5 frames (0.17 s) **ahead** of frames.bin and the stored proxy. `ArenaRecorder` handed the video encoder the same pixel buffer every frame and the encoder read it later. The stored 192 proxies were right (Pixel2Play-stem results stand), but every model at another size (all ViT runs) trained on rebuilt frames that showed the action's effect.
- **Your recordings are fine**: checked a Freerunning recording (offset 0 in 60 of 60 samples, difference ~1; ScreenCaptureKit gives every frame its own buffer). Read only; nothing written.
- Fixed (a copy per frame for the encoder) + regression test (`ArenaVideoAlignmentTests`). Demos regenerated as arena/{jump,drive}60b (same seeds). Deleted the 6.7 GB of cache my experiments had built from the misaligned arena videos (only those recordings' IDs; your Cache is back to its 28 MB correction buffer).
- Good moves (Phase 4), fine-tuned eyes, flow mouse head, labellers + video import, correction repeats: built (details below in the summary), tests pending.

## Built tonight (details in ARCHITECTURE.md and the plan's status table)
- **16:9 pictures** (Models › Vision › Picture shape) through every stage.
- **Pretrained eyes**: inside view (all maps over the patch grid), fine-tuning ("Eyes training: Fine-tuned", encoder at 0.1× the rate, sampled gradient frames), encoder kept fp32, loaded once.
- **Plans**: flow-matching mouse head (Hands › Mouse path › Flow), labeller models (Hands › Labeller).
- **Videos without input**: Library › Import Videos (re-wrapped, frame times, "Video · no inputs"), Guess Inputs with a labeller → pseudo-events beside the video; training and exams use them, skip unlabelled videos; Training › Data counts them.
- **Start from another model** (Overview › Starting point › Another model).
- **RL Training › Method: Good moves** (RECAP-style), Run toggle "Ask for good moves"; `atctl arena-rl` runs RL (either method) in the Test Arena.
- **Corrections count ×N** (Learning focus).
- New atctl: `arena-rl`, `import-video`, `pseudo-label`, `proxy-check`, `benchmark --dir`, `arena-gen --first-seed`, train flags `--eyes`, `--eyes-lr`, `--aspect`, `--mouse-head`, `--label-delay`, `--start-from`.

## 22:40: good moves works in the arena; second review's fixes

- **Good moves (Phase 4)**: Drive model `big-off` (81% of the expert) → 8 rounds × 8 episodes × 30 s of arena RL with good moves → **109% ± 11%** (exam on its rl-best). The value head warmed up for 5 updates (explained variance rose −3.6 → 0.3); the 2 policy updates after it lifted the mean episode reward from 26–31 to 40 (every episode 28–47, no crashes). The run took 60 min (GPU shared with 3 other jobs), over the 30-min budget. PPO on the same model is running for comparison.
- **Fixed from the second review**: the app didn't compile (Library modifier order); ViT models trained before tonight wouldn't load (unused stem's old shape now skipped); Pixel2Play import into 16:9 / ViT models (projection starts fresh; choosing Pixel2Play resets picture shape and eyes); **good moves never remembered past play in the app** (RL Training deleted episodes after each update): good-moves models now keep episodes across sessions, pruned to "Play remembered"; replay used the default cache root and could feed a wrong-size picture (now builds the model's own shape in the real Cache); labellers can't see past actions (would leak the answer); RL play always asks for good moves; the label embedding is frozen during behaviour training; arena exams, replay and mind map ask good-moves models for good moves; ViT encoding chunked (GPU timeouts); fine-tuned encoders carry over to fine-tuned targets; the starting checkpoint matches Run's; labelling uses the steadiest flow path, releases held keys at the end, refuses absolute-pointer labellers; splitting a labelled video drops its labels (guess per part); arena buffer copy checks format and size.
- **PPO on the same model, same play (8 × 8 × 30 s)**: 70% ± 7% (exam noise around the starting 81%). Its value head, learning only from each new batch, never explained the returns (explained variance −7.8 … −0.4), so all 8 updates were value warm-up and the policy never changed. Good moves' value head learned from all remembered play and was ready after 5 updates. Same play budget: good moves improved the model (81% → 109%), PPO hadn't started. Not a head-to-head of policy updates; it is the data efficiency good moves is for.
- **Pretrained eyes, measured properly** (DINOv3 small frozen, 192 px so it reads the lossless stored proxy, 4 tokens, past actions off, 1000 steps): Jump **45% ± 9%** of the expert (key F1 0.76). The 1% before was entirely the arena video misalignment. Still behind the Pixel2Play stem with 4 patch tokens (86%) on this simple game at this training length.
- The 192-px DINOv3 runs read the stored proxies; the regenerated jump60b/drive60b videos (made by a build before the pixel-format check) are garbage, so nothing at another size may use them. Only the stored 192 proxies of those folders are used.
- **Plans don't learn when to press** (look every 0.1 s: 10–29%; labeller with 0.1 s of hindsight: key F1 0.00, exactly each key's base rate). Diagnosing: Classic vs a one-step plan on the same data, 300 steps each.

## 00:20: found why plans couldn't learn

- Plans ignored the picture (visual reliance 0.001) and learned only each key's base rate, at every look rate and even as a labeller. Bisection on real Drive data, 300 steps, past actions off: Classic 52% (key F1 0.78); a one-step plan (look every step), which has the same trunk and the same data (a test proves the frames and keys are identical), 7–12% (key F1 0.00); not the compiled step (12% without it), not the head's shape (a decoder head like Classic's: 9%).
- **Cause**: the plan head's mouse outputs started random. In keyboard-only games every mouse target is 0, so the first updates were dominated by "make the mouse still", and the trunk learned to do that by ignoring the picture. **Fix**: the mouse rows start at zero (exactly still), held biases start at each key's share in the training data. Result: the one-step plan reaches **51% (key F1 0.56)**, level with Classic. The plan head is now also a small decoder like Classic's (projection + step positions + the model's decoder layers).
- Every plans result before this (Phase 2 table, the labeller) was hit by it; all are being re-run.
- **Plans after the fix**: Drive, a look every 0.1 s (a third of Classic's model runs), 1000 steps: **94% ± 9%** of the expert (key F1 0.82), up from 22–29%; Classic 91–92%, Off 81–108%. Jump and a look every act step are running.
- **RL Training for plan models** (Phase 2.3): good moves only (PPO needs per-action log-probabilities). Each look is one RL step: the episode stores its frame and the plan rows played until the next look (`plan.f32`, `meta.actPerLook`), rewards add up over those act steps, discounting runs at the look rate, and the plan is trained on the played rows given the look's label. RL Training picks good moves for plan models automatically (Method shows it, PPO disabled). `atctl arena-rl` runs it; a run on the 94% Drive plan model is queued.
- **Labeller**: after the plan fix it guesses presses at the right rate (keys held in 22% of steps, truth ~24%) and, shifted by one step, matches the real inputs on **94.9%** of steps (65.6% unshifted). The one-step lag was in importing, not the labeller: a video's frame times are exact fractions (k/30 s) while the step grid uses whole nanoseconds, so every frame landed a hair after its step and each step took the frame before. Imported frames are now placed 1 ms early (test: an imported video's steps see the same frames as the original recording). Re-running the labelling and the "8 min + labelled videos" policy.
- **Jump, plans, a look every 0.1 s**: 24% (key F1 0.66): Jump needs exact timing; a look every act step is running.
- UI snapshots checked (Models: eyes training, picture shape, hands with mouse path and labeller, RL method, starting model; Library: imported video). Imported videos no longer offer input replay (they have none).
