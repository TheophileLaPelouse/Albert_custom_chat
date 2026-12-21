# Makefile — convenience targets for common tasks.
#
#   make run        start the dev server (loads .env, cwd = project root)
#   make test       run tests
#   make lint       run clippy
#   make clean      shrink target/ to under 1GB (oldest artifacts removed first,
#                   warm cache kept) — run this whenever target/ looks big
#   make clean-time remove artifacts older than 30 days
#   make clean-full full wipe of target/ (cold rebuild next time)
#
# Tune the cap:  make clean SWEEP_MAXSIZE=2GB   (or export SWEEP_MAXSIZE)

SHELL := /bin/bash

.PHONY: run test lint clean clean-time clean-full

run:
	@set -a && source .env && set +a && cargo run

test:
	cargo test

lint:
	cargo clippy --all-targets

clean:
	scripts/clean-target.sh

clean-time:
	scripts/clean-target.sh --time

clean-full:
	scripts/clean-target.sh --full
