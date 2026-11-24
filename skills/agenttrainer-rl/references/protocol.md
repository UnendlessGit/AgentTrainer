# The AgentTrainer data bar: exact protocol

AgentTrainer's decoder (RLBar.swift) and episode rules (RLCollector.swift) define this. The
skill's `assets/roblox/AgentTrainerEnv.lua` and `assets/web/agenttrainer-env.js` are reference
encoders: when porting, follow one line by line.
`scripts/rlbar.py` encodes and decodes the same way. Run `rlbar.py vector` for a test vector.

## Contents
1. Pixels (layout)
2. Frame bytes
3. Inputs and the schema
4. CRC
5. Episode rules (what AgentTrainer expects over time)
6. Port checklist

## 1. Pixels

The bar is drawn on top of everything along the **bottom edge** of the game's screen or window,
as square **cells** that are pure black `#000000` or pure white `#FFFFFF`.

```
 ┌──────────────── full width, black background ───────────────────┐
 │ margin: 1 cell of black                                         │
 │ CLOCK ROW: ■□■□■□ … ■   (columns cells, white first, odd count) │
 │ DATA ROW 0: bits 0 … columns-1 of the frame bytes               │
 │ DATA ROW 1: …                                                   │
 │ … rows = ceil(frameBytes*8 / columns)                           │
 │ margin: 2 cells of black (rounded window corners never touch it)│
 └─────────────────────────────────────────────────────────────────┘
 total height = (rows + 4) * cell        x0 = (screenWidth - columns*cell) / 2
```

- **cell**: 8 logical points in Roblox (`config.cell`). Anything ≥ 6 physical pixels reads
  reliably. On Retina or HiDPI screens one point is 2 px, which is fine. The cell can be fractional
  after scaling, as long as each cell's centre 3×3 pixels stay clean.
- **columns** = `floor(screenWidth / cell) - 2`, minus 1 if even (must be **odd**), and at least 31.
- **Clock row**: column `c` is white when `c` is even. With an odd count it starts and ends white.
  AgentTrainer finds the bar by scanning rows bottom-up for ≥ 31 equal-width alternating runs.
- **Data rows** start directly below the clock row. Bit `i` of the frame goes to row `i / columns`,
  column `i % columns`. Bits are taken **most significant bit first** within each byte
  (`bit = (bytes[i/8] >> (7 - i%8)) & 1`). Cells past the last byte are black.
- White means a luma of 128 or more, averaged over the 3×3 pixels at the cell centre. Anything
  that greys, tints or blurs cells (bloom, tonemapping, colour grading, TAA/FXAA, motion blur,
  vignette, film grain, resolution scaling with bilinear filtering) can break it. Draw the bar
  after post-processing, unfiltered, at native resolution.
- The bar must be **fully visible and unobstructed**. Draw it above every other UI, including
  pause menus, loading screens and death screens. It must also stay visible while the game is
  waiting between episodes: AgentTrainer has to see `waiting` before it presses go.
- AgentTrainer **blacks out** the bar's rectangle in what the model sees, so the model never
  reads its own reward off the screen. You don't need to hide it from players during training.

## 2. Frame bytes (little endian)

| Offset | Size | Field |
|---|---|---|
| 0 | 1 | `0xA0 | version` (version = 1, so `0xA1`) |
| 1 | 1 | `state << 6 | endReason << 4` (low 4 bits: flags, 0) |
| 2 | 2 | frame counter, +1 every drawn frame, wraps at 65536 |
| 4 | 2 | episode number: **must change for each new episode** (+1, wraps) |
| 6 | 2 | time left in 0.1 s (`0xFFFF` = no limit). While waiting: 0 if a limit is set, else `0xFFFF` |
| 8 | 2 | time limit in 0.1 s (`0xFFFF` = none) |
| 10 | 4 | **reward so far this episode**, float32. A running total, not the change |
| 14 | 2 | input count `n` |
| 16 | 2 | schema hash = CRC-16 of the whole schema bytes |
| 18 | 2 | schema slice index = `frameCounter % sliceCount` |
| 20 | 2 | schema slice count = `max(1, ceil(schemaLen / 24))` |
| 22 | 24 | schema slice bytes (zero padded at the end) |
| 46 | 2·n | inputs as int16: `round(clamp((v - min)/(max - min)*2 - 1, -1, 1) * 32767)` |
| 46+2n | 2 | CRC-16 of bytes `0 … 45+2n` |

States: `waiting = 0`, `playing = 1`, `ended = 2`.
End reasons: `none = 0`, `success = 1`, `failure = 2`, `timeout = 3`.
Total frame size is `48 + 2n` bytes. Up to 4096 inputs are allowed, but keep it to a few dozen.

## 3. Inputs and the schema

The schema is sent in 24-byte slices, one per frame, so AgentTrainer can assemble it within a
fraction of a second:

```
"ATS1" (4 bytes) | count (u16) | for each input: nameLen (u8) | name (UTF-8, ≤ 255 bytes) | min (f32) | max (f32)
```

- Input order on the bar = schema order. Values are scaled into −1…1 using `[min, max]`.
- **Names are identities.** AgentTrainer gives each input name its own slot in the model (256
  slots over a model's life) and keeps the list with the model. Keep names stable across
  sessions. Renaming one starts a new, untrained slot and wastes the old one. Adding inputs
  later is fine.
- Use dotted lowercase names that say what they are: `car.speed`, `track.angle_ahead`, `goal.dx`.
- `time.left` is added automatically when the episode has a time limit: time left, −1 (none) to 1 (all).
  Don't send your own.
- Changing the input list (`defineInputs`) mid-game changes the hash; AgentTrainer re-reads it.

## 4. CRC

CRC-16/CCITT-FALSE: polynomial 0x1021, initial value 0xFFFF, no reflection, no final xor.
`crc16("123456789") = 0x29B1`.

```
crc = 0xFFFF
for byte in data:
    crc ^= byte << 8
    repeat 8: crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
```

## 5. Episode rules (from RLCollector)

```
waiting ──(go key F8)──► playing ──(endEpisode / time runs out)──► ended ──(~0.35 s)──► waiting
```

- **Start only on the go key (F8).** AgentTrainer presses it when it's ready. It holds episodes
  back while it updates the model, so a game that starts episodes by itself breaks training.
  An auto-start option for testing by hand is fine, but it must be off during training.
- **Go:** when F8 is pressed in `waiting`, run the game's reset, increment the episode number,
  zero the reward and switch to `playing` with the new time limit. Ignore F8 in any other state,
  and while a reset is still running: AgentTrainer presses again every ~0.8 s while it sees `waiting`.
- An episode is only used if AgentTrainer saw `waiting` or `ended` before it. Its first
  `playing` frame must also show time left ≥ limit − 2 s. Start the timer when play starts,
  not before a long reset.
- **Rewards only count while playing.** Add the final bonus or penalty *before* calling
  `endEpisode`; the running total on the `ended` frame is the last one read.
- **End reasons matter to learning:**
  - `success` and `failure` are **terminal**: nothing comes after them.
  - `timeout` is **not terminal**: the model assumes play could have gone on.
  - Use `failure` for real game over (crash, death, fell off) and `timeout` for running out of time.
- Keep the end reason on the bar through `ended` and `waiting` until the next episode starts.
  Keep `ended` on screen for about 0.35 s so AgentTrainer catches it at 30 decisions/s.
- **Always set a time limit.** Without one AgentTrainer cuts episodes at 600 s.
- If the bar disappears for more than about 2 s mid-episode, the episode is thrown away. So is an
  episode where the player takes over or the window leaves the front.
- Between episodes the model doesn't act. The game can freeze, fade or do anything while
  waiting, as long as the bar stays drawn.
- Draw and update the bar **every rendered frame**, after game logic. Because the reward is a
  running total, nothing is lost if AgentTrainer skips frames.

## 6. Port checklist

1. Write the byte encoder and CRC. Compare with `python3 scripts/rlbar.py vector` (same inputs,
   values and counter). The bytes must match, apart from possibly the last bit of an int16 if you
   truncate instead of rounding.
2. Draw the cells as described in section 1, in a top-most, unfiltered overlay layer.
3. Add the state machine in section 5, with F8 as the go key.
4. Screenshot the running game and run `python3 scripts/rlbar.py decode shot.png`. Take 3 to 5
   shots a moment apart to see the input names assembled from the schema slices.
