#!/bin/bash
# Usage: bash decision_making/cluster/upload.sh user@login-host /absolute/remote/ECE459 [--dry-run]
set -euo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo "Usage: $0 USER@HOST /absolute/remote/ECE459 [--dry-run]" >&2; exit 2; }
[[ "$1" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ && "$2" =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo 'Use a simple SSH host and absolute remote path (letters, digits, underscores, dots, slashes, hyphens).' >&2; exit 2; }
extra=(-azv)
if [[ $# == 3 ]]; then
    [[ "$3" == --dry-run ]] || exit 2
    extra+=(--dry-run)
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# No --delete: remote checkpoints/results survive uploads. Parent directory must exist.
rsync "${extra[@]}" \
    --exclude='__pycache__/' --exclude='.DS_Store' --exclude='runs/' \
    --exclude='blender/' --exclude='old/' \
    "$root/decision_making" "$1:$2/"
