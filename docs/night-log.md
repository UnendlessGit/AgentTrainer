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
- Each training/exam run must stay < 30 min.

## Log
