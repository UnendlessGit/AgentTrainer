# AgentTrainer website

**Live:** <https://unendlessgit.github.io/AgentTrainer/>

One minimal landing page for the AgentTrainer macOS app: the hero — **Record. Train. Run.**, a
**Download for macOS** button pointing at the latest DMG, and the app's Training-tab
screenshot — in the app's own OLED design system (true black, hairline panels, white
primary button, pulsing status dot, spring rise-in; see `Theme.swift` in the app repo).

## Files

| File | What it is |
|---|---|
| `index.html` | The whole page: title bar (brand + Docs / Downloads / Get Skill), hero, one-line footer. |
| `docs/` | The user guide: landing + Install, Record & Library, Models & Training, Run, The RL skill — T3-style sidebar, same design system. |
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

## GitHub Pages

Live at <https://unendlessgit.github.io/AgentTrainer/>, served from the `gh-pages` branch of
`UnendlessGit/AgentTrainer` — this folder *is* that branch. Update it by editing, `git commit`,
`git push`. Everything is relative, so the same folder also serves from any path (Finder
preview included). No build step.

## Screenshot

Rendered from the installed app; re-run after UI changes and copy into `img/`:

```bash
/Applications/AgentTrainer.app/Contents/MacOS/AgentTrainer --ui-snapshot /tmp/shots --tab training
```
