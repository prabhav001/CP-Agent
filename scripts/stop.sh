#!/usr/bin/env bash
# Stop whatever is running (the training pipeline, the ablations, the final evaluation) and remove
# the sandbox containers. Run the same script again to resume: every stage picks up where it was.
cd "$(dirname "$0")/.."
for pidfile in runs/*.pid; do
    [ -f "$pidfile" ] || continue
    # These scripts lead their own process group (setsid), so this stops everything they started.
    kill -TERM -- "-$(cat "$pidfile")" 2>/dev/null && echo "stopped $(basename "$pidfile" .pid)"
    rm -f "$pidfile"
done
sleep 5
docker ps -aq --filter label=cp-judge | xargs -r docker rm -f > /dev/null
