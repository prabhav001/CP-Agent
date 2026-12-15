#!/usr/bin/env bash
# Stop the overnight run and remove its sandbox containers. Run overnight.sh again to resume.
cd "$(dirname "$0")/.."
if [ -f runs/overnight.pid ]; then
    # overnight.sh leads its own process group (setsid), so this stops everything it started.
    kill -TERM -- "-$(cat runs/overnight.pid)" 2>/dev/null && echo "stopped"
    rm -f runs/overnight.pid
fi
sleep 5
docker ps -aq --filter label=cp-judge | xargs -r docker rm -f > /dev/null
