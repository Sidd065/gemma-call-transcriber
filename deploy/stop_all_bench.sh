#!/usr/bin/env bash
# Kill every benchmark process on this box.
#
# `pkill -f <pattern>` is unusable here: when this runs over ssh, the ssh
# session's own command line contains the pattern, so pkill kills the
# connection (and its own shell) before it kills anything else. Match by
# process, then exclude this script's entire ancestry by PID.
set -uo pipefail

self_tree() {                       # PIDs from $$ up to init
  local p=$$
  while [ "$p" -gt 1 ]; do
    echo "$p"
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
    [ -z "$p" ] && break
  done
}

mapfile -t MINE < <(self_tree)
is_mine() { local x; for x in "${MINE[@]}"; do [ "$1" = "$x" ] && return 0; done; return 1; }

killed=0
for pid in $(pgrep -f 'bench/bench\.py|bench/sweep\.sh|ab2\.sh|ab_rp\.sh|run_conc_sweep\.sh' 2>/dev/null); do
  is_mine "$pid" && continue
  kill "$pid" 2>/dev/null && killed=$((killed + 1))
done
sleep 2
for pid in $(pgrep -f 'bench/bench\.py|bench/sweep\.sh|ab2\.sh|ab_rp\.sh|run_conc_sweep\.sh' 2>/dev/null); do
  is_mine "$pid" || kill -9 "$pid" 2>/dev/null
done
echo "stopped $killed benchmark process(es)"
