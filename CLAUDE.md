# AgentTrainer — notes for coding agents

## Building the app: always into /Applications

Whenever you build the app — for the user, for testing, for a release, any reason — the result must
be `/Applications/AgentTrainer.app`, installed with:

```bash
scripts/install.sh
```

Never leave or run a separate copy of `AgentTrainer.app` anywhere else (`build/DerivedData/...`,
Debug builds, a release staging folder, a DMG you mounted), unless the user explicitly asks for one.

- `scripts/install.sh` builds Release, **moves** the app into `/Applications` and re-registers it,
  so macOS keeps Screen Recording, Accessibility and Input Monitoring and there is only one app.
- A second copy needs its own permissions and shows up in Spotlight, Launchpad and "Open With"
  next to the real one.
- If you had to build some other way (e.g. `xcodebuild ... -configuration Debug` to check that
  it compiles), delete that `AgentTrainer.app` afterwards and unregister it:
  `/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -u <path>`.
- A release: run `scripts/install.sh`, then make the DMG from `/Applications/AgentTrainer.app`
  (staging copies get deleted right after).

Unit tests (`scripts/test.sh`) don't build the app and are fine as they are.
