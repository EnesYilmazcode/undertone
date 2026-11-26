#!/bin/bash
# Copy a box's runs and logs to this PC before it is terminated.
#
# usage: bash aws/fetch.sh IP NAME
# Saves to hiss/runs/NAME/ (gitignored, along with the *.pt tensors).
set -euo pipefail

IP=${1:?usage: fetch.sh IP NAME}
NAME=${2:?usage: fetch.sh IP NAME}
DEST="$(cd "$(dirname "$0")/.." && pwd)/hiss/runs/$NAME"
KEY=~/.ssh/bismuth-render.pem

mkdir -p "$DEST"
scp -r -i "$KEY" -o StrictHostKeyChecking=accept-new "ubuntu@$IP:~/ud/runs" "$DEST/"
scp -i "$KEY" -o StrictHostKeyChecking=accept-new "ubuntu@$IP:~/ud/*.log" "$DEST/" 2>/dev/null || true
echo "saved to $DEST"
ls -la "$DEST" | head -20
