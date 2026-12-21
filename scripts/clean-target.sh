#!/usr/bin/env bash
# clean-target.sh — prune stale Cargo build artifacts so target/ doesn't grow unbounded.
#
# Why this exists: Cargo never removes old hashed artifacts from target/debug/deps
# or target/debug/incremental. Every dependency bump or rebuild leaves the previous
# files behind (this project's target/ grew to ~2.2 GB with 7,000+ files).
#
# Modes (default: enforce a size cap):
#   (no args)        cargo sweep --maxsize $SWEEP_MAXSIZE   (default 1GB)
#                    Removes the OLDEST artifacts until target/ is under the cap.
#                    The current build's artifacts are the freshest, so the warm
#                    cache survives. This is the "stop it from getting too big" mode.
#   --time [DAYS]    Remove artifacts older than N days (default 30).
#   --full           cargo clean — nuke everything (next build is a cold rebuild).
#
# Env overrides: SWEEP_MAXSIZE (default "1GB"), SWEEP_DAYS (default 30).
#
# Requires cargo-sweep (install once):  cargo install cargo-sweep --locked
# Preview what would be deleted:        cargo sweep --dry-run --maxsize 1GB

set -euo pipefail

cd "$(dirname "$0")/.."   # run from the project root (target/ lives here)

if ! command -v cargo-sweep >/dev/null 2>&1; then
  echo "==> cargo-sweep not found. Install it once with:"
  echo "    cargo install cargo-sweep --locked"
  echo "    Falling back to 'cargo clean' (removes everything — cold rebuild next time)."
  cargo clean
  exit 0
fi

MODE="${1:-}"
SIZE="${SWEEP_MAXSIZE:-1GB}"
DAYS="${SWEEP_DAYS:-30}"

case "$MODE" in
  --time)
    echo "==> cargo-sweep: removing artifacts older than ${DAYS} days"
    cargo sweep --time "$DAYS"
    ;;
  --full)
    echo "==> cargo clean (full wipe — next build is a cold rebuild)"
    cargo clean
    ;;
  *)
    echo "==> cargo-sweep: shrinking target/ to under ${SIZE} (oldest artifacts removed first)"
    cargo sweep --maxsize "$SIZE"
    ;;
esac

echo "==> done. target/ size:"
du -sh target 2>/dev/null || true
