#!/bin/bash
# Automatic offsite push for the wire test (Spencer, 2026-12-01, chat "Hardcoding neural nets": "build the automatic 5
# minute push"; "GitHub seems like a great place to put everything"). Every 5 minutes: copy the Dell's result files
# into raw/dell/ in a checkout of its own, write checksums, and land them on GitHub main with tools/land.py.
#
#   offsite_push.sh install   make the checkout and the launchd job (label com.spencer.wire-offsite-push)
#   offsite_push.sh run       one pass (what the job runs)
#   offsite_push.sh status    last pass, last push, whether the job is loaded
#   offsite_push.sh stop      unload the job (the checkout and log stay)
#
# Ends by itself: after UNTIL (below) or when $STATE/stop exists, a pass unloads the job. Owner: the wire test lane.
# Thread: "Hardcoding neural nets". It runs no model. It copies only .json .log .sh .py files under 5 MB (the 48 MB
# weight file is rebuilt by Lean, not stored). It never deletes: a file removed on the Dell stays in the repository.
set -uo pipefail
UNTIL=20261215
LABEL=com.spencer.wire-offsite-push
STATE="$HOME/.claude-garden/wire-offsite"
CK="$STATE/checkout"
REL=prototypes/map-and-light/wire-test
DELL=spencer@100.76.117.92
DIRS="${WIRE_OFFSITE_DIRS:-wire-test-20261130}"       # folders under ~/agent-work on the Dell, space separated
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
export PATH="/Users/spencer/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$STATE/push.log"; }

install() {
  mkdir -p "$STATE" || return 1
  if [ ! -d "$CK/.git" ]; then
    git clone --filter=blob:none --sparse git@github.com:polefx/project-garden.git "$CK" || return 1
    git -C "$CK" remote add github git@github.com:polefx/project-garden.git && git -C "$CK" fetch -q github main &&
    git -C "$CK" sparse-checkout set tools operations tests prototypes/map-and-light docs/handoffs garden &&
    (cd "$CK" && python3 tools/install_githooks.py) || return 1
  fi
  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$CK/$REL/offsite_push.sh</string><string>run</string></array>
  <key>StartInterval</key><integer>300</integer>
  <key>RunAtLoad</key><true/>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>$STATE/launchd.out</string>
  <key>StandardErrorPath</key><string>$STATE/launchd.err</string>
</dict></plist>
EOF
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
  launchctl bootstrap "gui/$(id -u)" "$PLIST" && echo "installed $LABEL, every 300 s, until $UNTIL"
}

stop() { launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null; echo "stopped $LABEL"; }

run() {
  mkdir -p "$STATE"
  if [ "$(date -u +%Y%m%d)" -gt "$UNTIL" ] || [ -e "$STATE/stop" ]; then log "end condition reached; unloading"; stop; return 0; fi
  if ! mkdir "$STATE/lock" 2>/dev/null; then
    if [ -n "$(find "$STATE/lock" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then rmdir "$STATE/lock"; log "cleared a stale lock"; fi
    return 0
  fi
  trap 'rmdir "$STATE/lock" 2>/dev/null' EXIT
  cd "$CK" || { log "FAIL no checkout at $CK"; return 1; }
  git pull -q --ff-only github main 2>> "$STATE/push.log" || log "note: could not fast-forward (land.py rebases anyway)"
  local got=0
  for d in $DIRS; do
    mkdir -p "$CK/$REL/raw/dell/$d"
    # logs any time (a running job's progress is a result too); other files only once untouched for a minute
    if ssh -o BatchMode=yes -o ConnectTimeout=15 "$DELL" "cd ~/agent-work/$d && { find . -maxdepth 1 -type f -size -5M -name '*.log' -print0; find . -maxdepth 1 -type f -size -5M \( -name '*.json' -o -name '*.sh' -o -name '*.py' \) -mmin +1 -print0; } | tar --null -T - -cf -" 2>> "$STATE/push.log" | tar -xf - -C "$CK/$REL/raw/dell/$d" 2>> "$STATE/push.log"; then
      got=1; (cd "$CK/$REL/raw/dell/$d" && find . -maxdepth 1 -type f ! -name SHA256SUMS | sed 's|^\./||' | sort | xargs shasum -a 256 > SHA256SUMS)
    else log "FAIL could not read $d from the Dell"; fi
  done
  date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/last-pass"
  [ "$got" = 1 ] || return 0
  local n; n=$(git status --porcelain -- "$REL/raw/dell" | wc -l | tr -d ' ')
  if [ "$n" = 0 ]; then return 0; fi
  printf 'Wire test: automatic offsite push, %s file(s) from the Dell\n\nCopied by offsite_push.sh (launchd %s, every 5 minutes). No model ran.\n\nAgent: wire-offsite-push (launchd script)\n' "$n" "$LABEL" > "$STATE/msg.txt"
  if python3 tools/land.py -F "$STATE/msg.txt" "$REL/raw/dell" > "$STATE/land.out" 2>&1; then
    log "pushed $n file(s): $(tail -1 "$STATE/land.out")"; date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/last-push"
  else log "FAIL land.py: $(tail -1 "$STATE/land.out")"; fi
}

status() {
  echo "last pass: $(cat "$STATE/last-pass" 2>/dev/null || echo never)"; echo "last push: $(cat "$STATE/last-push" 2>/dev/null || echo never)"
  launchctl print "gui/$(id -u)/$LABEL" 2>/dev/null | grep -E "state =|last exit code" || echo "job not loaded"
  tail -5 "$STATE/push.log" 2>/dev/null
}

case "${1:-}" in install) install;; run) run;; stop) stop;; status) status;; *) echo "usage: offsite_push.sh install|run|status|stop"; exit 2;; esac
