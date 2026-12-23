#!/usr/bin/env bash
# Stop the Cloudflare tunnel on this box. In a file so the kill pattern does
# not match the ssh session's own command line.
for pid in $(pgrep -f 'cloudflared tunnel' 2>/dev/null); do kill "$pid" 2>/dev/null; done
sleep 1
pgrep -f 'cloudflared tunnel' >/dev/null && echo "still running" || echo "tunnel stopped"
