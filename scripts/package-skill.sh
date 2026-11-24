#!/bin/zsh
# Zips skills/agenttrainer-rl into App/Resources/agenttrainer-rl.zip, which the app ships and
# installs for Claude Code / Codex (or saves for uploading to Claude). Run by build.sh; the zip is
# generated, not committed.
set -euo pipefail
cd "$(dirname "$0")/.."
SKILL=skills/agenttrainer-rl
OUT=App/Resources/agenttrainer-rl.zip
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
# -L: copy files, never links (the skill must stand on its own)
rsync -aL --exclude '__pycache__' --exclude '.DS_Store' --exclude '*.pyc' "$SKILL/" "$STAGE/agenttrainer-rl/"
mkdir -p App/Resources
rm -f "$OUT"
ditto -c -k --norsrc --keepParent "$STAGE/agenttrainer-rl" "$OUT"
echo "Packaged $OUT ($(du -h "$OUT" | cut -f1 | tr -d ' '))"
