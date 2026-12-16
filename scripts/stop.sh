#!/usr/bin/env bash
# Stop the pipeline and remove its sandbox containers. Run pipeline.sh again to resume.
cd "$(dirname "$0")/.."
if [ -f runs/pipeline.pid ]; then
    # pipeline.sh leads its own process group (setsid), so this stops everything it started.
    kill -TERM -- "-$(cat runs/pipeline.pid)" 2>/dev/null && echo "stopped"
    rm -f runs/pipeline.pid
fi
sleep 5
docker ps -aq --filter label=cp-judge | xargs -r docker rm -f > /dev/null
