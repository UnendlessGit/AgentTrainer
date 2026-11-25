# The Judge, good and bad marks, recording the AI, splitting: design

Status: built in 1.9.0–1.9.1 (2026-11-25).

## Good and bad marks
- `RecordingAnnotations.feedback: [FeedbackMark]` (start, end, good/bad, source: shortcut, painted, auto).
  Older recordings decode with none. Painting replaces the opposite kind where it overlaps and joins
  touching marks of the same kind.
- **While recording:** Reward (⌘9) and Punish (⌘0) mark the last seconds, the next seconds or both
  (Record › Good and bad: mode and seconds). The HUD flashes a green or red badge with the counts.
- **While the AI runs:** the same keys mark the recording of the AI (below). Corrections are never
  marked, automatically or by the keys.
- **Library:** a Good/bad lane on the timeline, a Good and bad panel (G or B where a stretch starts
  and again where it ends, edit times, remove), and Auto › Mark good and bad: the local labelling
  model watches 5 s clips and marks only what your written rules clearly call good or bad. It never
  changes your own marks; its marks show paler, with what it saw.
- **Behaviour Training** leaves bad moments out (Models › Behaviour Training, on by default).

## Recording the AI (Run)
- ⌘5 (or Record in the Run tab, or Start and record) keeps everything from that moment: the AI's
  input (synthetic events, which train like yours), any of yours, and the extra windows. Stopping
  saves an ordinary recording tagged `ai` with the model's name, in the Record tab's Save to folder.
- It reuses the rolling run recorder (segments are pinned while recording; the video is joined
  without re-encoding).
- New shortcuts never take a combination already in use (e.g. a custom ⌘5 Pause moves Record AI to
  the next free one).

## Splitting long recordings
- Record and Run › Split long recordings: parts of about 1–10 min, all the same length; shorter than
  1.5× stays whole. Optional: cut at the quietest second near each planned cut.
- Cuts snap to video keyframes, so video is cut without re-encoding; training frames are copied
  chunk by chunk; input carries the keys, buttons and pointer held at the cut into the next part;
  instructions, exclusions and marks move with their part; extra windows are split by host time.
  The original goes to the Trash only once every part is saved.
- The Library can split any recording (detail view › Split, or the list's context menu).

## The Judge
- A small second network per model (`<model>.atmodel/judge/`). Its eye is a frozen copy of the
  model's EfficientNet stem; the 12×12 feature grid is pooled to 6×6, squeezed per cell, and the
  last 8 moments (~0.8 s at ~10 a second) go through a small MLP to bad / neutral / good.
- **Optional: the AI's actions as context** (Models › Judge › What it sees). Per moment it also gets
  what was pressed (keys, buttons, mouse) since the moment before, including the action just chosen,
  so it can tell what the AI is trying to do. Learned from the input in the recordings; live it gets
  the AI's own choices. Training hides the picture or the actions for a whole example now and then
  (so it uses both) and hides random grid cells (so it can't memorise a few spots).
- Training: marked recordings in the model's training folders (or folders chosen for it), every 6th
  4 s stretch held out to check it; neutral moments thinned to 4× the marked ones; class weights;
  the best held-out check is kept. About 10 s for 5 minutes of footage.
- Library › Input activity › Judge draws its verdict under your marks.

## RL Training rewards
- Models › RL Training and the RL tab: reward from Game (the data bar), Judge, or Both.
- Judge reward per decision = strength × (p_good − p_bad) / decisions per second, credited to the
  decision before the frame it judges.
- Judge only: no data bar needed. Episodes run on a timer (5–180 s); an optional reset key is
  pressed between them, with a wait; with a reset key, an episode can end early when the Judge is
  sure (threshold, for at least N s) something bad is happening.
- The RL HUD shows a Judge meter (green ↔ red).

## Measured
- Split test: 30 s AI recording → 3 parts, no frame lost or doubled, proxy and video per part, held
  keys carried, marks moved.
- Judge on copies of 8 Slow Roads recordings with synthetic marks (steer right = good, left = bad):
  picture only, about 75–90% of good and 65–75% of bad held-out moments caught, ~15% false alarms;
  with actions only, 100% / 93%. Runs vary a lot with so few held-out moments.

Not built (by choice): 👍/👎 while the AI trains in RL, the periodic Check the Judge sheet, the
reward-hacking warning.
