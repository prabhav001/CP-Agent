#!/usr/bin/env bash
# Run a command with the right GPU libraries under WSL:  bash scripts/gpu.sh python -m eval.baseline
#
# A native Linux NVIDIA driver installed inside WSL shadows the Windows driver's
# libnvidia-ptxjitcompiler, and PyTorch then segfaults. Searching the Windows driver's folder
# first fixes it without uninstalling anything. Does nothing outside WSL.
set -euo pipefail

lib=$(ls /usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1 2>/dev/null | head -n 1 || true)
if [ -n "$lib" ]; then
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$(dirname "$lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$@"
