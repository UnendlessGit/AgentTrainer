# Model architecture revamp: plan

Status: **plan only** (2026-12-14). Nothing here is built. Sources are in §9; numbers marked *(est.)*
are estimates to be measured on this Mac.

---

## 1. What AgentTrainer is for, and the regime the model really lives in

AgentTrainer is a personal, local "teach an AI to play like me" studio: record yourself, train on the
Mac, watch it play live, take over and correct it, reward it in RL, and look inside its head. It
should stay fun, flexible and very configurable.

What this Mac's library and models say about real use:

| | |
|---|---|
| Games | Mostly Roblox: Freerunning / FreeRun Waypoint, Car Driving with map, Emergency, Etoh, Jailbreak, Blade Ball, Dig, Trash, FPS, Slowroads, Elkborn trials |
| Data per game | ~10 to ~170 min (Car Driving 166, Etoh 101, Freerunning 99, Emergency 73, Blade Ball 24) |
| Models actually trained | almost all **blank and small** (128 × 8, 256 × 4), at **30 or 60 decisions/s**, 5–10 s memory, 1k–20k steps. The P2P 150M/300M presets are barely used |
| RL | racing models, Roblox data bar, PPO in real time |

So the model that matters is **small, trained on minutes-to-hours of one game, running at 30–60 Hz**,
often with camera/mouse control, sometimes with RL on top. Pixel2Play was built for the opposite
regime (8,300 h, 40+ games, 150M–1.2B, 20 Hz), and its own paper says causal confusion is worst in
the small-data regime.

## 2. Diagnosis of today's model in that regime

1. **One token per frame through a huge linear layer.** The 12 × 12 × 112 EfficientNet grid is
   flattened and projected to one token. In the models actually used that projection is bigger than
   the whole transformer:

   | preset | image projection | transformer |
   |---|---|---|
   | Tiny 128 × 8 | 2.06M | 1.58M |
   | Small 256 × 4 | 4.13M | 3.16M |
   | Medium 384 × 6 | 6.19M | 10.6M |
   | P2P 150M | 16.5M | 126M |

   It's position-specific, easy to memorise with, and throws away *where* things are before the
   transformer sees them.
2. **8 of 12 tokens per step are past actions.** Two thirds of the backbone re-reads what the model
   just did, which is also the copycat route (today's main closed-loop failure, held back with 50%
   history dropout). Recent work drops action history entirely (Cortex, NitroGen) or decays the loss
   on repeated actions (Game-TARS, Gamer: ~85% of steps repeat the previous action).
3. **60 independent decisions per second.** Each tick samples a fresh action; nothing commits to
   "hold W for 300 ms". Chunked prediction is the single biggest documented BC improvement (ACT: 1% →
   44% success from chunking alone), and game agents now see at 5–10 Hz and act at 30 Hz through chunks
   (Lumine, Gamer). Cortex found 10 Hz decisions beat 20 Hz.
4. **Mouse as log bins fit to Windows counts at 20 Hz**, x and y sampled independently: coarse aim
   and camera control.
5. **One loss.** Only BC cross-entropy. Predictive objectives cut the data BC needs (Microsoft PIDM,
   2026, incl. a 3D game: plain BC needed 66% more data to match).
6. **Squashed square 192 × 192 frames.** The minimap, small targets and text are lost.
7. **Every game starts from zero**, though the library has ~13 h across similar Roblox games and
   pretraining helps most in low-data games (NitroGen: up to +52% at 30 h).
8. **Checkpoints are chosen by offline loss**, but offline loss/F1 doesn't track live play (P2P,
   Cortex). Closed-loop scores only exist in the Test Arena.
9. **RL only on-policy, in real time.** PPO on the full policy needs far more live play than one Mac
   can give; rewarded recordings and corrections can't be learned from offline.

Keep: recording / timeline / proxy pipeline, bit-identical GPU resize (P2P stresses this), streaming
KV ring with parity checks, constrained sampling, P2P import, compiled training, GPU warmer, inside
view, corrections, RL data bar, Test Arena, camera views.

## 3. Goals

- Play better closed-loop from 10–170 minutes of one game, at 30–60 Hz.
- Smoother, more human control: held keys and mouse sweeps.
- Faster training for small models (minutes, so experimenting is fun).
- More configurable but still understandable: a model = a few named parts + simple size presets (no game-specific presets).
- Nothing that exists breaks: today's architecture becomes the **Classic (Pixel2Play)** family; old
  models, checkpoints, P2P import, RL, inside view and camera views keep working.

## 4. The new family: "AgentTrainer v2"

A model is built from five parts, each a choice in the Models tab:

```
            look rate (your choice, ≤ act rate)            act rate (your choice, up to 60 Hz)
 frame ─► EYES ─► tokens ─► BRAIN (small causal transformer) ─► HANDS ─► chunk of actions ─► executor
                              ▲                                   │
            EXTRAS (training-only goals, game state, instructions)┘
```

### 4.1 Eyes: several spatial tokens per frame, aspect kept

- **Aspect-correct input** (e.g. 320 × 180 or 256 × 144 for 16:9) instead of a squashed square;
  proxies rebuilt from the HEVC video with the existing ProxyBuilder.
- **Encoder choices** (picked after the Phase 3 bench):
  - *P2P EfficientNet stem* (today's, fine-tuned), with a resampler instead of flatten → Linear. P2P
    itself supports 1–4 image tokens.
  - *Pretrained small ViT*: DINOv3 ViT-S/16 (21M, Meta licence) or SigLIP 2 B/16 (Apache 2.0,
    NitroGen's encoder). Cortex (2026) beat P2P-150M and NitroGen in Quake with **frozen DINOv3-S
    features, 41 tokens per frame, an 11M trainable trunk, 4.1 ms per decision**.
- **Frozen + feature cache ("Fast")** vs **fine-tuned ("Best")**. Evidence conflicts by data size:
  Cortex (475 h) does well frozen; CoRP (small robot data) lost ~20 points frozen and found
  fine-tuned + compressed tokens best. So both are offered:
  - *Fast*: encode every proxy frame once, store the tokens, and training never runs the encoder
    (Cortex: one epoch of 475 h in 3.3 min). Augmentation becomes a few cached augmented variants and
    token dropout. Disk estimate shown before building.
  - *Best*: fine-tune the last encoder blocks (or LoRA) at a low learning rate with P2P's augmentations.
  - PTP's two-stage trick links them: fine-tune the encoder with short clips, then cache and train the
    long-context policy on top.
- **Resampler**: K learned queries cross-attend to the patch grid, plus the CLS token → 1, 4, 16 or 48
  tokens ("Detail"). CoRP: 48 resampled tokens 97.0% vs 83.2% with all patches.
- **Foveated memory**: full K tokens for the current frame (or last 2–4 looks), 1–2 pooled tokens for
  older frames in the KV ring, so 10 s of memory stays cheap.

### 4.2 Brain: small trunk, no copycat channel, decoupled look and act rates

Both rates are per-model settings (any value, not a fixed list):

- **Act rate** (how often actions are sent): from slow (e.g. 5–10 Hz for a turn-based or menu game) up
  to 60 Hz. A low act rate is cheaper to train and run and needs shorter sequences for the same memory.
  Today's "Decisions per second" becomes this setting.
- **Look rate** (how often the model sees a new frame): any value up to the act rate.
- Time-based settings stay in seconds (memory, chunk length, reward horizon), so changing a rate
  doesn't silently change how far the model sees or plans. Mouse movement is learned per second, not
  per tick, so it carries over between rates.

- The same pre-norm block-causal transformer, RoPE and streaming KV ring (parity work kept).
- **Look rate.** The trunk runs at the look rate and outputs a chunk covering
  the next look interval plus lookahead at the act rate. Look rate is a per-model setting
  from slow (e.g. 5–10 Hz) up to the act rate itself (60 Hz = a fresh look every tick, still with
  chunked, held-state hands). Lower rates give the eyes more time per look (60 Hz act / 15 Hz look:
  ~4× the budget per look); Cortex found 10 Hz beat 20 Hz in Quake, but the right value is per game,
  so presets pick a default and the exams show what works.
- **Past actions: off · summary token · full (classic).** Default *off*: no previous-action input
  (Cortex: a dropped-out previous-action token gave no gain). Human-like holding comes from held-state
  heads and the chunk instead. *Summary* (1 token, not 8) stays for games that need it.
  The **Action-history dropout** slider stays and applies whenever past actions are on (Summary or
  Classic), exactly as today: random spans of past actions hidden behind the "unknown" token. It is
  disabled (greyed out) only while past actions are off, since there is nothing to drop.
- **Memory**: short dense window (1–3 s of looks) + pooled older tokens up to 10–30 s. Lumine peaked at
  a 10-frame window and NitroGen used 1 past frame, so long memory isn't the bottleneck. Recurrent
  long-term state (Gated DeltaNet / Mamba-2, both in the local mlx-swift-lm checkout) is research-track.

### 4.3 Hands: action chunks

The trunk's action token(s) feed a head that outputs a **chunk**: a set length in seconds (e.g. ~0.25 s =
8 act-steps at 30 Hz, 15 at 60 Hz, 3 at 12 Hz), executed in a receding horizon. The plan is replaced at every look. Chunks
are **never averaged** (temporal ensembling breaks multimodal/discrete actions; RTC paper).

- **Keys and buttons: held-state heads.** For each selected key/button and each act-step in the chunk,
  one on/off logit (BCE), sampled, masked by the allowed keys, and differenced into press/release
  events (Cortex). W+Shift is natural; the sorted 4-slot machinery goes away. Exact log-probabilities,
  so RL still works. Option for key correlations: a few masked-unmasking passes (discrete diffusion)
  over the chunk.
- **Mouse: continuous.** Simple: tanh/signed-log regression with smooth-L1 (Cortex). Best (mouse-aim
  and camera games): a tiny flow-matching head (4–10 Euler steps, ~1–3 ms *(est.)*) over the H × 2
  trajectory, conditioned on the sampled keys, with a stop-gradient into the trunk and a discrete
  mouse auxiliary loss feeding the trunk instead (pi0.5 "knowledge insulation"), so a noisy flow head
  can't wreck a trunk trained on little data.
- **Chunk consistency**: training-time real-time chunking: train with a random prefix of already-
  committed actions given as clean inputs (no inference cost). Prefixes are committed *future*
  actions, so they don't reopen the copycat channel. Inference-time RTC inpainting only if looks ever
  take longer than one act-step.
- **Classic head** (P2P autoregressive slots, per tick) remains for P2P-initialised models.

### 4.4 Extras: more learning signal from the same recordings

All are training-only (no inference cost), each a checkbox with a weight:

- **Changepoint weighting / repeat decay**: key-press onsets and releases weigh more; the k-th repeat of
  the same action weighs γ^(k−1) (Game-TARS: non-repetitive accuracy 12% → 39%, combat 14.5% → 22.2%).
- **Past-token prediction (PTP)**: also predict the last few actions. It helps the model *use* history
  without being fed it (PTP: ~70% vs ~15% success).
- **Inverse dynamics**: predict the action between look t and t+k from both frames (Seer/PIDM).
- **Predict the future**: predict the encoder tokens ~0.25–1 s ahead given the planned chunk, against a
  stop-gradient/EMA target (latent world-model objective; PIDM / GR00T N1.6 / UVA style).
- **Game state**: when a recording has a data bar (RL games) or Elkborn HUD slots, predict those values
  (speed, position, progress) from pixels. Cheap privileged supervision.
- **Value / progress**: reward-to-go or time-to-goal where rewards exist; initialises the RL value head
  and powers 4.6.

### 4.5 Starting points and more data

- **Starting point** choice: blank · P2P stem · P2P 150M (Classic) · *your base model* · another model.
- **Your base model**: pretrain one v2 model on the whole library (all games; game and instruction as
  the text token), fine-tune per game. Optionally add P2P's open dataset (8,300 h, MIT, includes
  Roblox) in cached-feature form.
- **Idle/jitter filtering** as a dataset option (Lumine kept 1,731 of 2,424 h; NitroGen kept chunks with
  ≥50% non-null actions).
- **Videos without inputs** (lowest priority): a non-causal IDM trained on your recordings labels
  input-less footage of the same game; a learned "no action" embedding lets unlabeled clips still train
  the eyes and the future-prediction goal (Dreamer 4). P2P found this lowers loss more than it improves
  play.

### 4.6 RL that needs fewer live games

Ordered by sample efficiency on one Mac playing in real time:

1. **Advantage-conditioned training (RECAP / CFGRL).** Train the value head on everything with rewards:
   rollouts, rewarded recordings, corrections. Then retrain with a "good / bad" token from the
   advantage, and Run asks for "good" (guidance strength is a Run slider). It's batch-iterative,
   reuses failures and needs no on-policy data.
2. **Off-policy residual RL** on a frozen chunked policy (IBRL / RLPD / ResiP with a chunked critic, as
   in Q-chunking): ~100k steps (≈ 1 h of play at 30 Hz) was enough in IBRL's robot settings.
3. **PPO** (today's, KL-anchored) stays for discrete heads; flow-mouse heads use ReinFlow-style
   noise if fine-tuned with PPO.
4. **Corrections in RaC style**: every recovery is paired with a correction and the episode ends after
   the intervention.

Research-track: Dreamer 4-style training inside a learned world model of the game.

## 5. Evaluation first: "Exams"

Offline loss doesn't predict play, so closed-loop scoring becomes a first-class feature:

- **Exam** = run a model for N fixed-length episodes and score it automatically:
  - Test Arena games (existing + new *Drive* with a minimap and *Jump* with timed gaps, both with
    scripted experts);
  - any game with an RL data bar (reward, progress, deaths are already on the bar), so a Roblox game
    with the env module is automatically an exam.
- Report milestones and failure types, N ≥ 10–20 episodes, and mean ± standard error.
- **Checkpoint selection by exam** where an exam exists; offline loss otherwise.
- Offline additions: P2P's **causality score** (KL change when frames are swapped, extending today's
  "visual reliance"), key-onset timing error (ms), hold-length error, mouse path error and jerk.
- A **leaderboard** per game: every model × checkpoint × exam, to see whether a setting helped.

## 6. Configurability and UX

**Principle: everything is configurable.** Every choice in §4 and §5 is a setting, not a constant:
eyes (encoder, input size, detail tokens, Fast/Best, which encoder blocks fine-tune, cached augmented
variants), brain (width, layers, heads, act rate, look rate, memory length and window, past actions),
hands (chunk length, key head, mouse head and its steps, re-plan / commit), extras (each goal on/off
with its weight and horizon), data (idle filter thresholds, repeat decay, changepoint weight), RL
(method and all its hyperparameters) and exams (episodes, length, scoring). Presets only fill in
defaults. Each setting gets a one-line explanation and, where it changes cost, a live estimate of
speed on this Mac, memory and training time. Rarely-touched settings go under an Advanced disclosure
rather than being removed.

- **Models › Build**: Eyes (encoder, input size, detail tokens, Fast/Best), Brain (width, layers, act
  rate, look rate, memory, past actions), Hands (chunk length, key head, mouse head), Extras (goals + weights),
  Starting point.
- **Presets by size, like today's** (no game or use-case names): e.g. Tiny, Small, Medium, Large for v2,
  plus the Classic Pixel2Play 150M / 300M presets. A preset sets width, layers and sensible defaults
  for the other parts; everything stays editable. Each shows speed on this Mac and estimated training
  time first.
- **Run**: "Look rate" and "Commit" sliders (reaction vs smoothness); RL guidance strength.
- **HUD / inside view**: a live **piano roll** of the planned keys and mouse path for the next ~0.3 s;
  sharper per-token attention maps (spatial tokens); exam leaderboard; optional "what it expects"
  view from the future-prediction goal (needs a small training-only decoder).
- **Settings › Storage**: feature-cache size and a **Clear Cache** button (the cache is rebuilt
  automatically the next time a Fast model trains).

## 7. Plan of work

Each phase ships on its own and is measured against Phase 0. Every check fits the ~30 minute total
test budget; real-game tests are for the user.

**Phase 0: measure (baseline)**
1. Exam harness: Arena + data-bar games, N episodes, milestone/failure counters, leaderboard storage.
2. New arena games: Drive (minimap) and Jump (timing).
3. Offline metrics: causality score, onset/hold timing error, mouse path error.
4. Baselines: current Tiny/Small vs **P2P-150M fine-tuned** on the benchmark folders + arena exams.
   P2P init is under-used and may already beat small blank models.
5. Benchmark folders are **read-only**: Freerunning, Car Driving with map, Blade Ball (others may be
   added later). They are only read for training and scoring: no trims, labels, exclusions, moves or
   deletes, and nothing written inside the recording packages. Anything derived from them (proxies at
   new sizes, feature caches, benchmark splits) goes into the app's Cache folder, which Clear Cache
   empties.

*Phase 0 status (2026-12-14): built.* Exams (Models › Exams, Run › Exam, `atctl exam / benchmark /
leaderboard`), Drive and Jump arena games, the new offline metrics. Baselines so far (arena data and
models in a scratch folder, Library untouched):

| exam | model | result |
|---|---|---|
| Recordings · Freerunning (13 held-out) | Freerunner V2.5 (256 × 4, 60 Hz) | loss 0.39 · key F1 0.72 · presses ±20 ms, 3% missed · holds ±279 ms · causality 0.7 · history +0.61 |
| Recordings · Freerunning (13 held-out) | Freerunner V2.6 (128 × 8, 60 Hz, 20k steps) | loss 1.28 · key F1 0.33 · ±48 ms, 24% missed · holds ±421 ms · causality 7.4 (overfit) |
| Test Arena · Drive, 10 × 60 s | Tiny 5M, 400 steps on 8 min of expert demos | 57% ± 15% of expert; 2 of 10 episodes never left the start |
| Test Arena · Jump (rules v1, retired), 10 × 60 s | Tiny 5M, 400 steps on 8 min | 99% ± 2% of expert: too easy to compare models |
| Test Arena · Jump (rules v2), 10 × 60 s | Tiny 5M, 400 steps on 8 min | 19% ± 6% of expert, 32 falls/bumps per episode (expert: 33–37 obstacles, 0 failures) |

Still to do (user's time, real games or long training): Car Driving with map and Blade Ball have no
trained model yet; P2P-150M fine-tuned vs a small blank model on the same folders; a game exam in
Roblox. History reliance (+0.5 to +0.6 loss when past actions are hidden) confirms the copycat issue
Phase 1 targets.

**Phase 1: cheap wins (work in Classic too)**
1. Past actions off / summary token; the Action-history dropout slider keeps working for Summary and
   Classic.
2. Changepoint weighting + repeat decay; PTP auxiliary loss.
3. Inverse-dynamics and game-state auxiliary goals.
4. Idle filtering.
5. Resampler (K = 1/4/16) for the conv stem.

*Phase 1 status (2026-12-14): built and committed.* Measured on 60 one-minute Test Arena episodes
per game (60 min of demos), Tiny model, 1000 steps, 10 exam games of 60 s, share of the expert:

| setting | Jump | Drive | mean |
|---|---|---|---|
| Classic | 27%, 85% | 91%, 92% | ~74% |
| Past actions off | 71%, 63% | 81%, 108% | ~81% |
| Summary | 61% | 92% | ~77% |
| Off + 4 patch tokens | 86% | 85% | ~86% |
| Off + key changes ×3 | 37% | 73% | ~55% |
| Off + extra goal 0.1 | 73% | – | |

With 8 min of demos the same settings scored 11–46% (Classic varied the most between runs).
Lessons: results vary a lot between training runs, so compare averages over seeds; with more data,
more image detail pays off; key-change weighting and fading repeats hurt; Attention tokens learned
slowly (14%) next to Patches. **Defaults for new size presets: past actions Off, 4 Patches tokens**
(Pixel2Play presets keep Classic); learning focus and extra goal stay off.

**Phase 2: Hands**
1. Held-state chunk head with press/release differencing; continuous mouse regression.
2. Configurable act rate and look rate, receding-horizon executor in AgentRuntime; training-time RTC
   prefixes.
3. Piano-roll HUD; RL log-probabilities for chunks.

**Phase 3: Eyes**
1. MLX bench on this Mac with a game running: P2P stem+resampler vs DINOv3-S/16 vs SigLIP2-B/16 vs
   ConvNeXt-T, at 320 × 180, at the look rate.
2. Aspect-correct proxies; feature cache (Fast) with Settings › Storage size + Clear Cache; fine-tune
   path (Best); foveated memory.
3. Port inside view (Grad-CAM per token), camera views and RL inputs to v2.

**Phase 4: learning loop**
1. RECAP-style advantage conditioning from rollouts, rewarded recordings and corrections.
2. RaC-style corrections.
3. Off-policy residual RL with a chunked critic.

**Phase 5: more data**
1. Multi-game base model; starting-point picker.
2. Flow-matching mouse head with knowledge insulation.
3. IDM pseudo-labelling of input-less footage.

*Phase 2–5 status (2026-12-15, overnight): built; measurements below.*

| item | status |
|---|---|
| 1.2 PTP (predict past actions) | covered by the extra goal "Predict what was just done" (the previous action, where hidden) |
| 1.3 Game-state goal (predict data-bar values) | **not built**: recordings don't store data-bar values yet (only RL episodes do) |
| 1.4 Idle filtering | built ("Skip idle stretches over", Learning focus) |
| 2.1 Held-state chunk head, continuous mouse | built (Models › Actions › Hands › Plans); later plan steps count ×0.25 by default (Learning focus), mouse rows start random when the data moves the mouse |
| 2.2 Act rate and look rate; receding-horizon executor | built; training-time RTC prefixes not needed: a look finishes inside one act step on this Mac, so plans never run late |
| 2.3 Piano-roll HUD; RL for plans | built. RL Training trains plan models with Good moves (one RL step per look; no log-probabilities needed); PPO stays Classic-only |
| 3.1 Encoder bench | `atctl vit-bench`; SigLIP2 and ConvNeXt not added (DINOv2/v3 cover pretrained eyes) |
| 3.2 Aspect-correct (16:9) frames; feature cache + Clear Cache; fine-tune ("Best") | built |
| 3.2 Foveated memory | **research track**: masking old steps down to summary tokens doesn't save time unless the memory cache is compacted, a rework of the streaming core; per-layer windows (`historySteps`) and memory length are already settings |
| 3.3 Inside view for v2 | built: pretrained eyes (all maps over the patch grid); plans (intents, decision and encoding maps, memory, state, mind map; per-action maps and occlusion not yet) |
| 4.1 Advantage conditioning (RECAP / CFGRL) | built as RL Training's "Good moves" method; Run asks for good moves (toggle). Classifier-free guidance strength not built (it needs two memory caches per step) |
| 4.2 RaC corrections | "Corrections count ×N" in Learning focus; arena corrections drive plan models properly |
| 4.3 Off-policy residual RL | **research track** (not built) |
| 5.1 Starting point: another model | built (keys matched by name; "Use its shape"). A multi-game base model is a model trained on several folders, then used as the starting point |
| 5.2 Flow-matching mouse head | built (Plans › Mouse path › Flow, knowledge insulation) |
| 5.3 Pseudo-labelling input-less video | built: Library › Import Videos; a labeller (Plans › Labeller) guesses inputs; Guess Inputs writes them beside the video |

**Measurements** (Test Arena, Tiny model, 60 one-minute demos per game unless noted, 1000 steps,
10 exam games of 60 s, share of the expert; one seed each unless two are listed):

| what | Jump | Drive |
|---|---|---|
| Classic (Phase 1 reference) | 27%, 85% | 91%, 92% |
| Past actions off + 4 patch tokens (default for new size presets) | 86% | 85% |
| Plans, a look every 0.1 s (a third of the model runs) | 24% (30–31% re-examined) | **94%** |
| Plans, a look every act step | 10% | 86% |
| Plans, every act step, later steps ×0.25 (now the plan default) | 47%, 30% (two seeds) | 84% |
| Plans, every act step, later steps ×0.25, 4 patch tokens | **65%**, 22% (two seeds; fewest failures: 6/episode) | |
| Plans, every act step, equal step weights, 4 patch tokens (control) | 21%, 7% | |
| Plans, a look every 0.1 s, later steps ×0.25 | | 88% |
| Plans + Summary past actions (equal step weights) | 9% | 77% |
| Frozen DINOv3 eyes, 192 px, 4 tokens, past off | 45% | 90% |
| DINOv3 eyes at 500 steps: frozen / fine-tuned | 10% (<3 min) / 20% (21 min) | |
| Good moves RL (8 × 8 × 30 s of arena play) from past-off Classic | | 81% → **109%** |
| PPO, same play | | 81% → 70% (value head never warmed up; policy unchanged) |
| Good moves RL from the 94% plan model | | 94% → 99% |
| 8 min of real demos (past off, 4 patches) | | 81% |
| 10 min of labelled videos only (labeller agreement 94.6%) | | 27% |
| 8 min of real demos + 10 min of labelled videos | | 85% |

Freerunning (your recordings, 13 held out, 60 Hz, Classic past actions, ~25 min of training each):
Pixel2Play 150M fine-tuned: loss 0.378, key F1 0.76, 3% missed presses, mouse error 44 pt/s; a
Small blank model: 0.741, 0.58, 42%, 122 pt/s. With little training time, starting from Pixel2Play
wins clearly (it leans on past actions more: +0.50 vs +0.18 when they're hidden).

Aim (mouse aiming; the scripted expert is superhuman at ~6 hits per second, so compared in hits
per minute): Classic 7.9; plans with the smooth mouse 0.1 before the mouse-row fix, 4.5 after;
plans with the **flow mouse 14.4** (best).

- **Plans** work after three fixes (see the night log): the head (zero mouse rows, base-rate
  biases), weighting the played steps (later steps ×0.25: Jump 10% → 47%, 65% with 4 tokens), and
  random mouse rows when the data moves the mouse (Aim 0.1 → 4.5 hits per minute). They match
  Classic on Drive at a third of the model runs and land in Classic's range on Jump; on Aim the
  flow mouse path beats Classic (14.4 vs 7.9 hits per minute) while the smooth one trails (4.5).
  Classic stays the default hands; plans are a per-model choice, and for mouse aiming the Flow
  mouse path is the one to pick.
- **Pretrained eyes** match the Pixel2Play stem on Drive, trail it on Jump at this length. Encoder
  time per frame on the M3 Max (`atctl vit-bench`, idle GPU): DINOv3 small 3.8 ms at 192 px, 4.1 ms
  at 224; DINOv2 small 3.7 / 4.4 ms; DINOv2 base 8.1 / 10.2 ms. The small ones fit a 60 Hz look rate
  with room for the rest of the model.
- **Good moves** turns the same play into a better model where PPO's value head isn't ready yet.
- **Pseudo-labels** are accurate (94.6% of steps exactly right). Videos alone train far worse than
  the same amount of real demos (compressed frames vs lossless); mixed with real recordings they
  don't hurt and may help a little (85% vs 81%, within noise). Best used as extra data next to your
  own recordings of the same game.

**Research track**: recurrent long memory; foveated memory with a compacted cache; off-policy
residual RL; world-model dreaming; a slow local VLM "coach" giving sub-goal instructions at
1–2 Hz (Lumine/SIMA-style thinking, only if action-only models plateau).

## 8. Compatibility, risks, decisions

- `PolicyArchitecture` gains a `family` (classic / v2). Classic loads, trains and runs as now.
  Classic-only: P2P import and the autoregressive slot head. P2P's stem can seed v2 conv eyes.
- Model files stay JSON-compatible (optional fields, as done for views and RL).
- Risks:
  - ViT latency next to a running Roblox client (the look rate is the knob).
  - Feature-cache disk use (~10–50 KB per frame *(est.)*).
  - Chunking can slow reactions (re-plan every look).
  - Frozen features may underfit fine-grained games (Best mode).
  - Every option multiplies the test matrix (presets keep the default paths few).
- Licences: DINOv3 uses Meta's own licence; SigLIP 2 is Apache 2.0; P2P weights and data are MIT;
  NitroGen is non-commercial (ideas only).
- Decisions (2026-12-14):
  - Presets are by size only, like today's; no genre / game presets.
  - No recording "wobble" (DART noise injection).
  - Act rate and look rate are both configurable (up to 60 Hz), per model.
  - Everything is configurable; presets only set defaults.
  - The Action-history dropout slider stays and applies to Summary and Classic past actions.
  - Feature cache of ~5–30 GB per game is fine, with a Clear Cache button in Settings.
  - Benchmark folders: Freerunning, Car Driving with map, Blade Ball (or others as needed), never
    edited or deleted; derived files live in the Cache folder.

## 9. Sources (2025–2026 unless noted)

- Open P2P, arXiv 2601.04575 · github.com/elefant-ai/open-p2p
- Cortex, arXiv 2607.22739 (frozen DINOv3 tokens, held-state heads, no action history)
- NitroGen, arXiv 2601.02427 (SigLIP2 + flow-matching chunks, gamepad, pretraining gains)
- Lumine, arXiv 2511.08892 · Game-TARS, arXiv 2510.23691 · Gamer, arXiv 2611.18397 · SIMA 2, arXiv 2512.04797
- Dreamer 4, arXiv 2509.24527 · VPT (2022) · D2E, arXiv 2510.05684
- ACT, arXiv 2304.13705 (2023) · BAKU, arXiv 2406.07539 · pi0 2410.24164 · knowledge insulation 2505.23705
- Real-Time Chunking 2506.07339 · training-time RTC 2512.05964 · FAST 2501.09747
- Past-Token Prediction 2505.09561 · keyframe-focused BC (Wen 2021) · Fighting Copycat Agents 2010.14876
- CoRP 2610.08183 (preprint) · DINOv3 (Meta 2025) · SigLIP 2 2502.14786 · FastViTHD 2412.13303
- Seer 2412.15109 · PIDM 2601.21718 · UVA 2503.00200
- RECAP / pi*0.6 2511.14759 · CFGRL 2505.23458 · IBRL 2311.02198 · Q-chunking 2507.07969 · ResiP 2407.16677 · ReinFlow 2505.22094
- HG-DAgger 1810.02890 · RaC 2509.07953
- Unverified / abstract-only: Lumine 2, Genie 4, Mirror, CoRP (unreviewed), RECAP's 2× claim, RaC's 10× claim.
