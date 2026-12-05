# AgentTrainer website

One minimal landing page for the AgentTrainer macOS app: the hero — **Record. Train. Run.**, a
**Download for macOS** button pointing at the latest DMG, and the app's Training-tab
screenshot — in the app's own OLED design system (true black, hairline panels, white
primary button, pulsing status dot, spring rise-in; see `Theme.swift` in the app repo).

## Files

| File | What it is |
|---|---|
| `index.html` | The whole page: title bar (brand + Docs / Downloads / Get Skill), hero, one-line footer. |
| `styles.css` | The design system in CSS (colours, buttons, window frame, motion, responsive). |
| `script.js` | Fetches the latest release from the GitHub API so the Download button and version line always point at the current DMG (offline fallback included), plus the rise-in reveal. |
| `agenttrainer-rl.skill` | The RL skill package — zip of the app repo's `skills/agenttrainer-rl/` (same packaging as `scripts/package-skill.sh`). The top-bar **Get Skill** link downloads it. |
| `img/` | `training.png` (hero + og:image), `icon-128.png` / `icon.png` (favicon, touch icon — dark-mode renders). |

## Preview locally

```bash
cd agenttrainer-website
python3 -m http.server 8123
# open http://localhost:8123
```

(Opening `index.html` straight from Finder also works.)

## GitHub Pages later

Everything is relative, so the folder can be served from any path: drop it in a repo's
`docs/` or push it to a `gh-pages` branch and set Pages to that branch. No build step.

## Screenshot

Rendered from the installed app; re-run after UI changes and copy into `img/`:

```bash
/Applications/AgentTrainer.app/Contents/MacOS/AgentTrainer --ui-snapshot /tmp/shots --tab training
```
