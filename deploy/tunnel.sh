#!/usr/bin/env bash
# Publish this box's worker port through the account's Cloudflare tunnel.
#
# The token is read from a root-only file rather than the environment or a
# command line, because an argv is visible in `ps` to every process on the host.
#
# cloudflared is fetched as a static binary rather than through apt: the
# bootstrap is installing ffmpeg at the same time and the two contend for
# /var/lib/apt/lists/lock, which killed the tunnel install on the first box.
set -uo pipefail
TOKEN_FILE=${TOKEN_FILE:-/workspace/.tunnel_token}
BIN=${CLOUDFLARED_BIN:-/usr/local/bin/cloudflared}
[ -s "$TOKEN_FILE" ] || { echo "no tunnel token at $TOKEN_FILE"; exit 1; }

if ! command -v cloudflared >/dev/null 2>&1 && [ ! -x "$BIN" ]; then
  arch=$(uname -m)
  case "$arch" in
    x86_64)  pkg=amd64 ;;
    aarch64) pkg=arm64 ;;
    *)       echo "unsupported arch $arch"; exit 1 ;;
  esac
  url="https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$pkg"
  echo "downloading cloudflared ($pkg)"
  curl -fsSL --retry 3 -o "$BIN.tmp" "$url" || { echo "download failed"; exit 1; }
  chmod +x "$BIN.tmp" && mv "$BIN.tmp" "$BIN"
fi
CF=$(command -v cloudflared || echo "$BIN")
"$CF" --version

# cloudflared finds its edge servers with an SRV lookup, and vast.ai's network
# answers SRV queries with REFUSED (rcode 5) from both 1.1.1.1 and 8.8.8.8 -
# plain A records and outbound 443 are fine, only SRV is broken. --edge takes
# the addresses directly and skips discovery. These are Cloudflare's published
# tunnel edge ranges (198.41.192.0/24 and 198.41.200.0/24, port 7844); the list
# is stable, and EDGE_ADDRS overrides it if that ever stops being true.
# --edge takes ONE address per flag and is repeated; a comma-separated list
# fails with "too many colons in address".
EDGE_ARGS=()
if [ -n "${EDGE_ADDRS:-}" ]; then
  IFS=, read -ra _e <<< "$EDGE_ADDRS"
  for a in "${_e[@]}"; do EDGE_ARGS+=(--edge "$a"); done
else
  for i in 7 27 37 47 57 67 77 107 167 227; do EDGE_ARGS+=(--edge "198.41.192.$i:7844"); done
  for i in 13 23 33 43 53 63 73 113 193 233; do EDGE_ARGS+=(--edge "198.41.200.$i:7844"); done
fi

# TUNNEL_TOKEN in this process's environment, not in argv.
export TUNNEL_TOKEN="$(cat "$TOKEN_FILE")"
exec "$CF" tunnel --no-autoupdate --metrics 127.0.0.1:2000 \
  "${EDGE_ARGS[@]}" --protocol quic run
