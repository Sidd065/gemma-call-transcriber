# vast.ai template onstart for gemma-call-transcriber. Runs on EVERY container
# start, so it has to handle three cases:
#   * first boot            - nothing on disk: clone, then bootstrap
#   * ordinary restart      - code on disk: start it; update from GitHub only
#                             if possible. Never depend on GitHub or the token
#                             to come back up - a rotated token must not turn
#                             every restart into an outage.
#   * host wipe             - vast can hand back an empty container (it did,
#                             2026-09-22): same as first boot.
# The repo is public, so this needs no token. If it ever goes private, GH_TOKEN
# comes from the vast ACCOUNT env vars, never from the template - a template's
# env is readable from every instance created from it.
# /workspace does not exist in the sglang image, so create it before logging
# into it; otherwise the first-boot log is silently lost.
mkdir -p /workspace/app /workspace/logs
exec >>/workspace/onstart.log 2>&1
set -uo pipefail
echo "[onstart $(date -u +%FT%TZ)] container start"
export DEBIAN_FRONTEND=noninteractive
REPO="${REPO:-Sidd065/gemma-call-transcriber}"; BRANCH="${BRANCH:-main}"; APP=/workspace/app
# git asks this for a login only when GitHub demands one, so a missing or expired
# token does not matter while the repo is public. Single-quoted: $GH_TOKEN is
# expanded by git's helper shell, so it never appears in any process's argv.
export GIT_TERMINAL_PROMPT=0
CRED='!f(){ echo username=x-access-token; echo password=$GH_TOKEN; };f'
if [ -s "$APP/deploy/bootstrap.sh" ]; then
  if [ -d "$APP/.git" ]; then
    git -C "$APP" -c credential.helper="$CRED" fetch -q --depth 1 origin "$BRANCH" && git -C "$APP" reset -q --hard FETCH_HEAD \
      && echo "[onstart] updated to $(git -C "$APP" rev-parse --short HEAD)" \
      || echo "[onstart] WARN: update failed; starting the code already on disk"
  else
    echo "[onstart] code on disk is not a git clone - starting it as is"
  fi
else
  echo "[onstart] no code on disk - cloning $REPO"
  command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git; }
  ok=0
  for i in 1 2 3 4 5; do
    rm -rf "$APP.tmp"
    git -c credential.helper="$CRED" clone -q --depth 1 -b "$BRANCH" "https://github.com/$REPO.git" "$APP.tmp" && { ok=1; break; }
    echo "[onstart] clone attempt $i failed"; sleep $((i*15))
  done
  [ "$ok" = 1 ] || { echo "FATAL: clone failed - is $REPO still public? If not, GH_TOKEN needs read access to it"; exit 1; }
  rm -rf "$APP" && mv "$APP.tmp" "$APP"
  echo "[onstart] cloned $(git -C "$APP" rev-parse --short HEAD)"
fi
unset GH_TOKEN GITHUB_API_TOKEN GEMINI_API_KEY
# Detached, so the onstart returns and SSH is usable while the model loads.
cd "$APP" && setsid nohup bash deploy/bootstrap.sh </dev/null >>/workspace/logs/bootstrap.log 2>&1 &
echo "[onstart] bootstrap launched (pid $!) - follow /workspace/logs/bootstrap.log"
