# AgentTrainer architecture

## Processes and modules

| Piece | Where | What it does |
|---|---|---|
| `AgentTrainer.app` | app process | SwiftUI UI, recording (ScreenCaptureKit + event tap), real-time inference, HUD |
| `AgentTrainerEngine.xpc` | XPC service | training jobs (crash-isolated, frees GPU memory when done) |
| `ATCore` | package | formats (recordings, models), action space, timeline alignment, key catalog |
| `ATCapture` | package | capture, input tap, Metal resizer, recording session, OCR, Test Arena |
| `ATModel` | package | the Pixel2Play policy in MLX, streaming stepper, checkpoint import |
| `ATTraining` | package | dataset, loader, augmentation, trainer, validation |
| `ATLanguage` | package | EmbeddingGemma instruction encoder, Auto Label (talks to a model server over its OpenAI-style API) |
| `ATRuntime` | package | live agent loop, action executor, arena evaluator |
| `atctl` | CLI | parity checks, benchmarks, arena data, headless training |

## The model (Pixel2Play, ported exactly)

Per timestep, 12 tokens: `[text, image, thinking, a_out, 8 action tokens]`.

- **Image**: EfficientNet-B0 `features[0:6]` on 192×192 RGB (`/255`, no mean/std) → flatten → Linear → LayerNorm → 1 token.
- **Text**: EmbeddingGemma-300m, masked mean of the last hidden state (no Dense/normalize) → Linear(768→D, no bias); absent → learned "no text" token.
- **Backbone**: pre-norm transformer, fp32 RMSNorm, fused qkv, QK-RMSNorm over the full width, interleaved RoPE (base 1e4) on the flat token index, SwiGLU, no final norm. Block-causal mask: image-type tokens see each other inside a step; `a_out` is never read by other tokens; `a_out(t)` can't see actions(t); past actions are visible.
- **Action decoder**: 3-layer causal transformer at width D with one learned KV sink per layer; inputs `[proj(a_out), emb(a0..a7)]`; teacher-forced in training, sampled (Gumbel-max) at inference. Sampling is constrained to valid actions: key and pointer slots must form a sorted set (0, or a class above the previous slot's; only 0 after a 0), the form every training label has, and a model that doesn't move the mouse always samples "no movement". RL Training also rules out what the Run-tab permissions block, and PPO scores the sampled action under exactly these constraints (stored with each episode), so the probability it trains is that of what was done.
- **Actions**: 4 key slots (sorted set), 2 pointer slots, mouse dx/dy bins (P2P's log-spaced edges, truncated-normal decoding). AgentTrainer extends the vocabularies (full keyboard, back/forward buttons, scroll folded into the pointer slots, optional absolute pointer grid) without changing the 12-token layout, so P2P's weights load directly; new rows start silent.

Parity: on fixed inputs the MLX port matches P2P's PyTorch logits to 7·10⁻⁵ (`atctl parity`, `tools/p2p_reference`).

### Layout options (beyond P2P; per model, fixed once trained)

- **Past actions** (`PolicyArchitecture.pastActions`): *classic* (P2P: the 8 action slots of each
  earlier step are tokens), *summary* (one token per step: the slot embeddings plus their positions,
  added and scaled by 1/√S) or *off* (no past-action tokens; 4 tokens per step instead of 12). All
  three have the same parameters; only `PolicyLayout.slots` (8 / 1 / 0) changes. Action-history
  dropout and "unknown" tokens apply to classic and summary. The stepper's single pass becomes
  `[actions(t−1) if any, text, image(s), thinking, a_out](t)`.
- **Image detail** (`imageTokens` = 1, 4, 9 or 16; `imageTokenizer`): 1 is P2P's flatten → Linear.
  More tokens are made by *patches* (the 12 × 12 stem grid cut into g × g regions, each flattened
  through one shared Linear, plus a learned position per token; grids that don't split evenly are
  zero-padded) or *attention* (`TokenResampler`: each cell projected plus a learned cell position,
  K learned queries attend over the cells, then an MLP; plain matmul attention because MLX's fused
  kernel has no gradient for a handful of queries; no per-cell normalisation, which would make empty
  cells as strong as busy ones). Extra image tokens sit with the other image-type tokens
  (`PolicyArchitecture.imageTypeExtras`), so the mask is unchanged. The inside view's encoding map
  shows each cell's share of its patch token, or where the attention queries look.

Streaming parity holds for every combination (`LayoutOptionsTests`).

### Eyes: pretrained encoders (`PolicyArchitecture.encoder`)

- **Encoders** (Models › Vision & language › Eyes; downloads in Settings › Downloads): the
  Pixel2Play stem (default, trained with the model), DINOv2 small/base (facebook/dinov2-*, Apache 2.0,
  patch 14) or DINOv3 small (timm/vit_small_patch16_dinov3.lvd1689m, DINOv3 License, patch 16, rotary
  positions on the patch tokens, 4 register tokens). `ViTEncoder` matches PyTorch: DINOv2 small
  1.4·10⁻⁵ mean difference (position embeddings resized with PyTorch's bicubic), DINOv2 base
  1.6·10⁻⁵, DINOv3 small 8·10⁻⁷ (`atctl vit-parity` against Transformers / timm).
- **Frozen** (default, "Fast"). The encoder never trains and is never saved with checkpoints;
  `loadWeights` loads it once from the Pretrained folder (`PolicyModel.pretrainedRoot`). Its output is
  pooled to 17 vectors per frame (CLS + a 4 × 4 grid of patch regions, region i covering cells
  ⌊i·n/4⌋ ..< ⌊(i+1)·n/4⌋ along each side, so any grid size works); a small trainable adapter
  (`ViTEyes`) makes the image tokens: K = 1 the CLS token, K = 4 or 16 regions each with the CLS token
  added, plus a position per token, LayerNorm. The frozen encoder stays fp32 everywhere (cache,
  training, Run: `keepsFP32` and `convert(to:)` skip `eyes.encoder.*`), so Run sees exactly the
  features training learned from.
- **Fine-tuned** (`eyesTraining = .fineTune`, "Best"): no cache; the encoder learns at
  `eyesLearningRateScale` (default 0.1×) of the rate (a per-parameter rate in `FusedAdamW`). Every
  frame is encoded each step but only `visionGradientFrames` random ones carry gradients (scaled
  n/k, as for the stem), so memory stays bounded. Fine-tuned encoders are saved in checkpoints.
- **Feature cache** (`FeatureCache`): every proxy frame of a recording is encoded once into
  `Cache/features/<encoder>-<size>/<recording id>.atfeat` (fp16; ~13 KB a frame for the small
  encoders). Training and validation read it instead of decoding and encoding frames, so no picture
  augmentation for these models. Run and exams encode live. Settings › Storage shows the cache's size
  and clears it (features and frames resized for training; rebuilt when needed; recordings untouched).
  Models whose frames change per clip (absolute-pointer marker, tiled views) encode their frames as
  they train instead.
- **Inside view**: heatmaps over the encoder's whole patch grid (`ViTEyes.patchGrid`). The re-run
  rebuilds the tokens from the grid and the CLS output (held fixed), so decision, per-action and
  occlusion maps work as for the stem; the encoding map is each patch's share of the region tokens
  (`patchShares`). One-token (CLS-only) models have no encoding map.
- Extra camera views still use the Pixel2Play stem.

### Picture shape (`PolicyArchitecture.frameAspect`)

Square (Pixel2Play: the screen squashed) or 16:9. `frameSize` is the width; 16:9 heights are whole
patches of the eyes (`frameHeight(width:)`: 192 → 112, DINOv2 224 → 126, DINOv3 224 → 128). Every
stage works on W × H: the GPU resizer and cursor marker, proxies (`proxy-<W>x<H>.atproxy`, made into
the Cache, never into recordings), the augmentation kernels and `Geometry` (pointer labels follow
the warp), datasets, all tokenizers (grid rows × columns), both encoders' position tables (bicubic
DINOv2, rotary DINOv3), RL episodes (`frameHeight` in their meta), Run, arena, replay, mind map,
tiled views (along the bottom of a wide picture) and the inside view (`Insight.columns`).

### Hands: plans (`PolicyArchitecture.hands = .plans`)

- **Rates.** `stepRateHz` is the act rate (actions sent per second, any value up to 60);
  `lookRateHz` how often the model runs (a whole fraction of the act rate, `lookRate`). Memory
  (`contextSteps`) counts looks. Classic models look at every act step, so nothing changes for them.
- **Head.** `PlanHead` turns a_out into `planSteps` act steps (default 0.25 s, always at least until
  the next look): a small decoder like Classic's (a_out projected, one learned position token per
  step, the model's decoder layers, causal), then per step a held logit for every key and pointer
  event and the mouse (x, y) through tanh. The mouse rows of the output layer start at zero (the
  mouse exactly still) and training starts each held bias at that key's share of the training
  steps: with random mouse rows, keyboard-only games spent the first updates quietening the mouse
  and the model learned to ignore the picture. When the training data moves the mouse (on more
  than 1% of steps), training gives the mouse rows `Linear`'s random start (`wakeMouse`): rows that
  are exactly zero pass no mouse gradient back, and on Aim the mouse loss never moved in 1000 steps
  while the click learned. Relative mouse uses a signed log scale (`ActionSpaceConfig.mouseToUnit`:
  asinh(d/8)/asinh(62.5), ±500 units → ±1); absolute pointer maps 0...1 to −1...1. No bins.
- **Past actions** are one token per look: `Linear(planWidth → D)` of what happened since the last
  look (`planSummary`: keys and buttons held at the end or pressed in between, mouse added up), or
  none (Off). The learned "unknown" token stands in under action-history dropout.
- **Loss** (`PlanLoss`): binary cross-entropy summed over keys and pointer events + 2 × smooth L1
  (β 0.05) on the mouse, a masked mean over the plan's act steps. The steps after the first
  `actStepsPerLook` (the ones Run plays before the next look) count `planLaterWeight` (Learning
  focus › Later plan steps count, default 0.25): with equal weights, a look at every act step gave
  the played step 1/8 of the learning, and Jump plans scored 10% of the expert; at 0.25, 47% (65%
  with 4 tokens), Drive unchanged (84–88% vs 84–94%).
- **Data.** Recordings are prepared at the act rate (`PreparedRecording.planRows`); a clip is
  `contextSteps` looks, one frame every `actStepsPerLook` act steps, each with the next `planSteps`
  rows as targets and the summary of the previous interval as history (`ClipLoader.loadPlan`).
  Clips start on a look.
- **Run / exams / replay.** The stepper returns a `PlanOutput` per look; `PlanOutput.actions` samples
  it with one random number per key or button for the whole plan (held where its probability is
  above it), so a key is held through a run of likely steps instead of flickering, capped at the
  model's simultaneous keys and pointer events. `PlanNoise` draws them per look; keeping a key's
  number while it's held (AT_PLAN_KEEP_NOISE=1) helped Jump's long presses but made Drive's taps
  stick (a kept number is biased low), so it's off. The runtime plays the plan act step by act step and
  looks again every `actStepsPerLook` steps (no averaging of overlapping plans). The HUD's piano roll
  (`PlanPreview`) shows the plan.
- **Validation** (`PlanValidator`) scores what Run executes (each look's first `actStepsPerLook`
  steps at the act rate): key and click F1, press timing, mouse error and jerk, causality (Bernoulli
  KL with time-shifted frames), visual and history reliance. Metrics carry `plan = true`; "best"
  uses the plan loss + ½ history reliance.
- **Past actions** in training: look t's past-action token holds what Run plays from that look
  (its first `actStepsPerLook` rows), which the next look reads, exactly as Run's "since the last
  look" summary.
- **Mouse path** (`mouseHead`): Smooth (regression) or **Flow** (`FlowMouseHead`): a ~0.2M
  flow-matching head draws the H × 2 path from noise in 8 Euler steps, conditioned on the decision
  state. Knowledge insulation (pi0.5): it learns from `stopGradient(a_out)` while the smooth
  regression keeps teaching the trunk about the mouse. Run draws with noise × temperature;
  validation uses zero noise. A test shows it keeps two opposite moves apart where regression
  averages them.
- **Labellers** (`labelDelaySeconds`): a plan model whose targets are the actions `labelDelaySteps`
  before each look. Seeing a moment of what followed makes it an inverse-dynamics model; it never
  plays. `PseudoLabeller` runs it over an imported video (`VideoImporter`: re-wrapped, frame times,
  `meta.videoOnly`) and writes `pseudo-events.bin` + `meta.pseudoLabels`; training and exams read
  them (`RecordingIO.readTrainingEvents`) and skip unlabelled videos.
- **RL Training** learns plan models with good moves (one RL step per look; see below); the **mind
  map** steps a plan model at its looks.
- **Inside view for plans:** intents (each key's and button's held probability, the mouse's
  direction, confidence) and the decision map (gradient of the first act step's chosen held state)
  come from the plan's first act step; encoding map, memory and state as for Classic.
- **Not yet for plans:** PPO, screen text and typing, and the per-action maps and occlusion test. Inference is synchronous
  (a look takes less than an act step on this Mac), so real-time-chunking prefixes aren't needed yet.

### Streaming inference

`PolicyStepper` runs **one** 12-token backbone pass per timestep: the previous step's action tokens plus this frame's `[text, image, thinking, a_out]` (equivalent to P2P's two passes because nothing sees same-step actions except other action tokens). The KV cache is a ring of `memory × rate` timesteps (10 s × 30 Hz = 300 steps = 3600 tokens), keys stored with RoPE applied and periodically re-based so positions never lose precision. Streaming matches the full forward to 2·10⁻⁶ across window slides. The 8-step decoder sampling loop is compiled. P2P-150M (183M params) with a full 10 s window: **13 ms / step (~76 FPS) on an M3 Max**.

**GPU clock.** At a fixed 30 Hz the model leaves the GPU idle about half the time, and macOS then lowers the GPU clock: paced steps drifted from 14 ms to 30–37 ms after a few hundred steps (p90 30 ms), even though unpaced steps stay at 13 ms. `GPUWarmer` fixes this by queueing a tiny one-threadgroup spin kernel after each step that ends ~2.5 ms before the next tick, so the GPU stays clocked up without competing with the model (paced 700-step run: mean 13.9 ms, p99 17.8 ms; live in-app: 14.5 ms early vs 14.6 ms late). Settings → Performance → "Keep the GPU clocked up while a model runs" (on by default).

## Recording and alignment

Frames carry ScreenCaptureKit's display time; input events carry their CGEvent timestamp, converted to the same host clock (domain auto-detected). A recording stores HEVC video, a **lossless 192×192 proxy made from the raw frames with the same Metal Hamming resize used at inference**, and binary frame/event timelines. Training resamples to the model's rate: the input at tick k is the latest frame displayed by τk, the label is the input in (τk, τk+1] (Pixel2Play's convention), keys/buttons = held at the end **or pressed during** the window (P2P loses quick taps), pointer deltas and scroll summed. Measured key-to-frame latency on this machine: 16 ms median, ±5 ms jitter (Sync Check).

## Training

- fp32 master weights + AdamW state, bf16 compute model (3× faster, half the memory of fp32).
- **Stem gradient sampling**: a random subset of frames (32 per batch, the same number from each clip) goes through EfficientNet with gradients scaled N/K (unbiased), the rest without gradients. BatchNorm statistics are frozen (clips are single-recording, so batch statistics would be biased). 10 s clips at 30 Hz train at ~1.4 s/clip, ~11 GB peak.
- P2P loss (CE / log #classes per head + z-loss), warmup + cosine schedule, gradient clipping, P2P's clip-consistent augmentations.
- **Learning focus** (training settings, off by default): `changeWeight` (steps where the keys or
  buttons held change count that many times), `repeatDecay` (the k-th step in a row with exactly the
  same action counts `decay^(k−1)`, at least 5%), `idleSeconds` (training leaves out what follows the
  first 0.5 s of a stretch with no input longer than this). Weights go into the loss as a weighted
  mean; validation and exams always count every human step once.
- **Extra goal** (`inverseDynamicsWeight`, off by default): a training-only head on a_out predicts the
  previous step's action (keys and buttons as sets, mouse bins) wherever it was hidden from the model
  (history dropout, or past actions off). Its weights (`aux_idm.*`) are saved with checkpoints but
  never built by Run or RL.
- **Anti-copycat action-history dropout** (beyond P2P): past-action tokens are hidden in random spans and replaced by a learned "unknown" token, forcing decisions from vision. In the Test Arena this raised vision-only agreement with the expert from 34% to 78%.
- Validation on held-out *recordings*: per-head NLL/perplexity, relative cross-entropy vs. label frequency, key/click onset F1, mouse direction/correlation, visual reliance (frames shuffled in time), history reliance (past actions hidden), language reliance (instruction removed). The stem runs once per validation clip; the four passes reuse its tokens.
- **Best model and early stopping** (both optional): every validation that lowers the held-out loss saves checkpoint `best` (never pruned; Run uses it unless another is pinned). The loss compared is the average of the held-out loss with past actions visible and with them hidden, so a model that copies itself doesn't win on history alone. Early stopping ends the run after N checks without improvement.
- **Runs**: an unfinished run resumes with its schedule and optimizer state. Anything else (a finished run, weights from RL Training, a checkpoint picked to start from) starts a new run from those weights with a fresh optimizer and its own warmup and schedule; step numbers keep counting over the model's life.
- **Absolute pointer labels** move with the augmentation's rotation, scale and shift, so a click stays on what it was on.
- **Corrections**: the moments between pressing the correction shortcut and your first input (at most 0.5 s) are left out of the loss; the pointer is captured the way the model's training recordings had it (also in Run).

### Starting points

`ModelDefinition.startFrom` (another model, optional checkpoint): when a model with no checkpoints
starts training, `transferWeights` copies every weight with the same name and shape and rebuilds
per-key rows (action heads and embeddings, plan outputs, plan summary input) by key name, so W stays
W across games with different key lists; everything else starts fresh. Models › Overview shows what
differs in shape and offers "Use its shape". `atctl train --start-from other.atmodel`.

### Corrections

`TrainingHyperparameters.correctionRepeats`: correction recordings (Run's correction shortcut,
arena corrections) are cut into clips that many times per pass, each at another phase (RaC: short,
aimed at the model's mistakes). Arena corrections drive plan models with their look/play loop.

### RL Training (PPO)

- While it plays, the runtime stores with every decision the log-probability of the sampled action (under the constrained policy) and the value head's estimate; PPO uses these as the behaviour policy and the old values instead of recomputing them. Episodes cut off by the length cap keep the value of the state they stopped in (bootstrap); running out of a game's time limit is a real end when the time left is one of the model's inputs.
- Clips put a full memory of context before every trained decision (`memory − 1` decisions, then the trained span), so training sees exactly what the model saw while playing; attention never reaches further back than the memory.
- GAE: the discount and the credit horizon (λ) are both half-lives in seconds, converted at the model's rate.
- The PPO step (forward + backward) is one compiled graph; gradient clipping uses the norm of everything one step updates (both optimizers).
- `rl-best` keeps the weights that played the best batch, judged by mean reward minus its standard error.

### RL Training: good moves (RECAP / CFGRL style)

`RLHyperparameters.method = .goodMoves`. Each update learns from every episode of this model's RL
sessions up to `episodeMemoryMinutes` of play (off-policy): RL Training keeps a good-moves model's
episodes after each update and session (Cache/rl-sessions/<model id>-<time>), pruned to that much
play, newest kept. The value head (run without a label)
scores every decision; GAE advantages rank them and the best `goodShare` are labelled good, the rest
bad. The model then imitates every decision given its label (−log π(a | s, label), plus the pull
toward the starting model); `labelDropout` of the clips are trained without a label, and only those
train the value head, so it never sees the label. The label is a zero-initialised embedding
(`rl_quality`, rows: unknown/good/bad, unknown fixed at zero) added to the thinking token, so
existing models are unchanged until trained. Run (and RL Training's own play) ask for "good"
(`RuntimeOptions.asksForGoodMoves`, a Run toggle). `atctl arena-rl` runs either method end to end
in the Test Arena (score = reward, failures = penalty).

Good moves is filtered imitation: it sharpens moves already in the play and can't discover one the
model never makes (from a blank model, the synthetic test's D key is never pressed). Given play
that holds right and wrong moves it learns far faster than PPO (the test: 20/20 reward by update 6
vs PPO's ~12 after 20); from a blank model, PPO is the one that explores.

### Training speed (same math, measured on the Compact 60M model, 10 s × 30 Hz clips, batch 3)

| | step | frames/s |
|---|---|---|
| before | 2.15 s | 420 |
| after | 1.30 s | 690 |

What changed, each checked against the original path:
- **Vision stem.** BatchNorm statistics are frozen, so each BatchNorm is folded into its conv weights and bias + SiLU run as one fused kernel; the squeeze-excite gates and the projection's BatchNorm are folded into per-sample 1×1 projection weights. Depthwise convolutions get a hand-written backward (MLX's grouped-conv gradients were 10–40× slower than the forward): strided input gradients via zero-insertion + a stride-1 correlation, weight gradients via a small Metal kernel. Stem forward+backward: 5× faster. Each frame now goes through the stem once (sampled frames with gradients, the rest without), instead of the sampled ones twice.
- **Attention.** The mask is causal at timestep granularity, so attention is computed in query blocks that read only the keys they can see (exactly equal, ~40% fewer scores), with an additive mask (faster in MLX's fused kernels).
- **Whole step compiled.** Forward + backward is one `compile`d graph (fused elementwise ops, no re-tracing); identical loss and gradients to the uncompiled step.
- **Optimizer.** AdamW with bias-corrected moments (as PyTorch / `MLXOptimizers.AdamW(biasCorrection: true)`), each parameter's update + bf16 copy one fused kernel; same checkpoint format. (MLX's default skips bias correction, which made the first steps 3–6.5× larger than the learning rate and still 1.6× at step 500.)
- **Augmentation.** Warp, colour and blur are single Metal passes reading the uint8 frames (190 → 40 ms per step).
- **Embedding gradients in fp32.** Found while checking the compiled step: in bf16, the action-embedding gradients (thousands of contributions scatter-added into a few rows) differed by up to 18% between identical runs. The compute copy now keeps these four tables in fp32 (agreement 4·10⁻⁸). This is a precision fix, not a speed change.
- Verification: in fp32, new vs original gradients differ by 1.2·10⁻⁷ overall; in bf16 both paths are equally far from an fp32 reference (0.50% overall). P2P parity (8·10⁻⁵) and streaming parity are unchanged; unit tests cover each rewrite. Larger batches gave no extra throughput (the GPU is saturated), so automatic batch size is unchanged.

## Exams

Offline loss doesn't predict how a model plays (Pixel2Play and Cortex both found this), so models are
compared with **exams**, stored per model in `<model>.atmodel/exams.jsonl` (`ExamRecord`, append-only)
and shown as leaderboards in Models › Exams (`atctl leaderboard`).

- **Test Arena** (`ArenaExam`): N fixed-length episodes on fixed seeds (`seed + i`, the same games for
  every model), each with the scripted expert's and random input's score on the same seed; headline =
  share of the expert (0% random, 100% expert) ± standard error, plus failures (crashes, falls, wrong
  targets). Drive (top-down car, chase camera, north-up minimap, 24 checkpoints per lap, leaving the
  road is a crash) and Jump were added for this. Jump (rules v2): hold D to run, Shift to sprint,
  Space jumps higher the longer it is held; gaps (wide ones need a sprint), walls up to near the
  highest jump, low beams that must not be jumped into, and narrow gaps under a beam that need a
  small hop. Its expert plans each jump by simulating the game. A game's `rulesVersion` is part of
  the exam kind, so results under different rules never share a leaderboard. The expert's jitter
  has its own random stream, so a seed gives the same game whoever plays it.
- **Games** (Run › Exam): in a game with an AgentTrainer data bar, `RLCollector.onEpisodeResult`
  reports every episode seen from its start and played without a takeover (saved for training or not);
  after N episodes Run saves reward, ending and length per episode and stops.
- **Recordings** (`RecordingExam`): held-out Library recordings scored with training's validator.
  Which ones: `TrainingSplit.examRecordings`, which redoes training's split over the model's folders
  (so none were trained on), or takes the folder's default 10% for folders the model never trained on.
  `atctl train --data <folder>` holds out only the first recording (arena runs are scored by
  playing); with `--exam-split` it holds out exactly that default 10%, so `atctl benchmark --dir`
  scores none of its training recordings.
  Recordings are only read (resized frames go to the Cache folder; screen-text models are refused
  because reading text writes an index into the recording). Metrics added to `ValidationMetrics`
  (also logged by training): total loss, P2P's causality score (KL of the policy with real vs
  time-shifted frames), press onset error and missed presses (matched within 250 ms), hold-length
  error, mouse error in points/s and jerk relative to the human.

## Language

- **Instructions**: EmbeddingGemma text token (P2P), instruction dropout, timed segments edited in the Library or written by Auto Label (P2P used Gemini with a goal-level prompt; AgentTrainer adapts that prompt for any vision model in Splash, LM Studio, Ollama or another OpenAI-compatible server, sending each clip as timed frames plus an exact input log, and following per-folder notes kept in `.autolabel-notes.md`).
- **Screen text** (optional): Apple Vision OCR at 2 Hz, top items embedded with EmbeddingGemma + boxes. A zero-initialized summary is added to the thinking token (so it enters the 10 s memory) and items feed a **gated cross-attention memory** in the action decoder (gate starts closed, Flamingo-style), so pretrained behavior is unchanged until training opens it.
- **Literal typing** (optional): instruction bytes join the decoder memory; typing bursts in recordings become `type "…"` instructions automatically.

## Run

A fixed-rate loop on a real-time thread: newest captured frame → shared GPU resize → stepper → action executor (key/button diffs, relative deltas or absolute pointer, scroll), all events tagged as synthetic. Run-tab permissions filter actions without touching the model. Physical input pauses the model and becomes its action history; corrections can be recorded for DAgger-style fine-tuning (model-controlled ranges are masked from the loss).
