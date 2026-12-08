#!/usr/bin/env bash
# Download only robotstudio_so101/ from MuJoCo Menagerie, pinned to one commit.
# The result goes to third_party/mujoco_menagerie/ (gitignored, never committed).
set -euo pipefail

COMMIT=79a68d43c43bf2a2b281495be4c0fe7759506db2
REPO_URL=https://github.com/google-deepmind/mujoco_menagerie.git
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/mujoco_menagerie"

if [ -f "$DEST/robotstudio_so101/scene.xml" ] && [ "$(git -C "$DEST" rev-parse HEAD 2>/dev/null)" = "$COMMIT" ]; then
    echo "SO-101 model already present at $COMMIT"
    exit 0
fi

rm -rf "$DEST"
git clone --filter=blob:none --no-checkout "$REPO_URL" "$DEST"
git -C "$DEST" sparse-checkout set robotstudio_so101
git -C "$DEST" checkout "$COMMIT"
echo "Fetched robotstudio_so101 at $COMMIT"
