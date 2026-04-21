#!/bin/bash
# monitor_logs.sh — Categorize solver logs into live / failed / finished
# Usage: ./monitor_logs.sh          (foreground, Ctrl+C to stop)
#        nohup ./monitor_logs.sh &  (background)

set -u
BASEDIR="$(cd "$(dirname "$0")" && pwd)"
LOGDIR="$BASEDIR/logs"
OUTDIR="$BASEDIR/output"
INTERVAL=${1:-20}   # seconds between scans (default 20)

mkdir -p "$LOGDIR/live" "$LOGDIR/failed" "$LOGDIR/finished"

categorize() {
    local logfile="$1"
    local dirname="$2"

    # 1) Still being written? → live
    if find "$logfile" -mmin -3 2>/dev/null | grep -q .; then
        echo "live"
        return
    fi

    # 2) Contains error markers? → failed
    if grep -qiE "Convergence failure|Exception|Segmentation|SIGTERM|SIGKILL|Abort|MPI_ABORT|error occurred" "$logfile" 2>/dev/null; then
        echo "failed"
        return
    fi

    # 3) Contains a timestep number AND file is no longer being written → finished
    #    (lifex doesn't print a "done" message, so we check it advanced past step 1
    #     and the file stopped growing)
    local last_step
    last_step=$(grep -oP 'timestep number\s+\K[0-9]+' "$logfile" 2>/dev/null | tail -1)
    if [ -n "$last_step" ] && [ "$last_step" -gt 1 ]; then
        echo "finished"
        return
    fi

    # 4) Fallback — old and tiny = probably failed
    echo "failed"
}

echo "[monitor_logs] Started. Scanning every ${INTERVAL}s. Ctrl+C to stop."
while true; do
    # Clear all category symlinks
    rm -f "$LOGDIR/live/"*.solver.log 2>/dev/null
    rm -f "$LOGDIR/failed/"*.solver.log 2>/dev/null
    rm -f "$LOGDIR/finished/"*.solver.log 2>/dev/null

    for logfile in "$OUTDIR"/*/solver.log; do
        [ -f "$logfile" ] || continue
        dirname=$(basename "$(dirname "$logfile")")

        cat=$(categorize "$logfile" "$dirname")
        ln -sfn "../../output/$dirname/solver.log" \
                "$LOGDIR/$cat/${dirname}.solver.log"
    done

    # Also link PBS stdout/stderr into live/
    for f in "$BASEDIR"/isa_*.log "$BASEDIR"/isa_*.err; do
        [ -f "$f" ] || continue
        ln -sfn "../$(basename "$f")" "$LOGDIR/live/$(basename "$f")"
    done

    sleep "$INTERVAL"
done
