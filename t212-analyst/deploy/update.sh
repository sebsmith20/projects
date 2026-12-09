#!/usr/bin/env bash
# Manual one-command updater for Oracle VM (/opt/t212-analyst)
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/t212-analyst}"
REPO_URL="${REPO_URL:-https://github.com/sebsmith20/projects.git}"
BRANCH="${BRANCH:-main}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[1/4] Cloning ${REPO_URL} (${BRANCH})..."
git clone --depth=1 --branch "$BRANCH" "$REPO_URL" "$TMP_DIR/repo"

echo "[2/4] Syncing files to ${APP_DIR} (preserving .env, .venv, data)..."
rsync -av \
  --exclude='.env' \
  --exclude='.venv' \
  --exclude='data' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  "$TMP_DIR/repo/t212-analyst/" "${APP_DIR}/"

echo "[3/4] Installing dependencies & running pytest..."
cd "$APP_DIR"
.venv/bin/pip install -q -r requirements.txt
.venv/bin/pytest

echo "[4/4] Restarting systemd services..."
sudo systemctl restart t212-monitor t212-telegram-bot
sudo systemctl is-active t212-monitor t212-telegram-bot
echo "Update complete!"
