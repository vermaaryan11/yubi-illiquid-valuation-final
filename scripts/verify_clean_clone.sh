#!/bin/sh
# Verify the submission from a fresh clone of an exact commit SHA.
#   sh scripts/verify_clean_clone.sh [SHA]        (default: HEAD of this repo)
# Steps: clone -> checkout SHA -> assert clean tree, no `latest`, hashed lock ->
#        make test -> time make run -> check outputs exist and are deterministic.
# Uses Docker when available (the graded path); otherwise PYTHON (default: python).
# MAKE overrides the make binary (e.g. MAKE=mingw32-make on Windows).
set -eu

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
SHA=${1:-$(git -C "$REPO_DIR" rev-parse HEAD)}
WORK=$(mktemp -d 2>/dev/null || mktemp -d -t verify)
trap 'rm -rf "$WORK"' EXIT

echo "== cloning $REPO_DIR @ $SHA into $WORK"
git clone --quiet --no-local "$REPO_DIR" "$WORK/repo"
cd "$WORK/repo"
git -c advice.detachedHead=false checkout --quiet "$SHA"
test "$(git rev-parse HEAD)" = "$(git -C "$REPO_DIR" rev-parse "$SHA")"
test -z "$(git status --porcelain)" || { echo "FAIL: clone not clean"; exit 1; }

echo "== static gates"
if grep -RIn --exclude-dir=.git --exclude=verify_clean_clone.sh -E '(:latest\b|==\s*latest|@latest)' . ; then
  echo "FAIL: 'latest' found"; exit 1
fi
for lock in requirements.lock requirements-dev.lock; do
  grep -q -- '--hash=sha256:' "$lock" || { echo "FAIL: $lock has no hashes"; exit 1; }
  if grep -E '^[A-Za-z0-9_.-]+' "$lock" | grep -v '==' ; then
    echo "FAIL: unpinned requirement in $lock"; exit 1
  fi
done
grep -q '^FROM python:3.11.9-slim@sha256:' Dockerfile || { echo "FAIL: base image not digest-pinned"; exit 1; }

echo "== make test"
${MAKE:-make} test

echo "== time make run"
START=$(date +%s)
${MAKE:-make} run
END=$(date +%s)
ELAPSED=$((END - START))
echo "make run took ${ELAPSED}s"
[ "$ELAPSED" -lt 180 ] || { echo "FAIL: make run exceeded 3 minutes"; exit 1; }

for f in predictions.csv eval_predictions.csv metrics.json calibration.png; do
  test -s "outputs/$f" || { echo "FAIL: outputs/$f missing"; exit 1; }
done

echo "== determinism: second run must give byte-identical predictions"
cp outputs/predictions.csv "$WORK/first.csv"
${MAKE:-make} run >/dev/null
cmp "$WORK/first.csv" outputs/predictions.csv || { echo "FAIL: non-deterministic output"; exit 1; }

echo "PASS: verified commit $SHA from a fresh clone"
