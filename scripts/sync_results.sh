#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_PATH="${RCLONE_REMOTE:-gdrive:research_runs/censored-safe-vla-bo}"
LOCAL_DIR="${LOCAL_DIR:-$REPO_ROOT/runs}"

if ! command -v rclone >/dev/null 2>&1; then
  echo "ERROR: rclone is not installed."
  echo "Install on Ubuntu/WSL2 with:"
  echo "  curl https://rclone.org/install.sh | sudo bash"
  echo "Then configure Google Drive remote named 'gdrive':"
  echo "  rclone config"
  exit 1
fi

REMOTE_NAME="${REMOTE_PATH%%:*}:"
if ! rclone listremotes | grep -qx "$REMOTE_NAME"; then
  echo "ERROR: rclone remote '$REMOTE_NAME' is not configured."
  echo "Run 'rclone config' and create a Google Drive remote named '${REMOTE_NAME%:}'."
  exit 1
fi

mkdir -p "$LOCAL_DIR"
echo "Syncing lightweight experiment artifacts:"
echo "  From: $REMOTE_PATH"
echo "  To:   $LOCAL_DIR"

rclone copy "$REMOTE_PATH" "$LOCAL_DIR" \
  --exclude "*.pt" \
  --exclude "*.pth" \
  --exclude "*.ckpt" \
  --exclude "*.safetensors" \
  --exclude "*.bin" \
  --progress

echo "Sync complete. Latest metrics files:"
find "$LOCAL_DIR" -maxdepth 3 -name "metrics.json" -printf "  %p\n" 2>/dev/null || ls -la "$LOCAL_DIR"
