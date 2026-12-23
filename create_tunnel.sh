#!/usr/bin/env bash
set -euo pipefail

# Fail fast if the token isn't set
: "${CLOUDFLARE_TUNNEL_TOKEN:?Set CLOUDFLARE_TUNNEL_TOKEN first}"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

# --- Install cloudflared only if the binary is missing ---
if ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared not found, installing..."

  $SUDO mkdir -p --mode=0755 /usr/share/keyrings
  curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg \
    | $SUDO tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null

  echo 'deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main' \
    | $SUDO tee /etc/apt/sources.list.d/cloudflared.list >/dev/null

  $SUDO apt-get update && $SUDO apt-get install -y --no-install-recommends cloudflared
else
  echo "cloudflared already installed: $(cloudflared --version)"
fi

echo "Starting cloudflared tunnel..."
exec cloudflared tunnel --no-autoupdate run --token "$CLOUDFLARE_TUNNEL_TOKEN"
