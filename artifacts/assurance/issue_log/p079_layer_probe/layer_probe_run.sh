#!/usr/bin/env bash
# P-079 / O-LAYERS, read-only measurement: run the test tree and the paper lanes of a clone with the
# layer-rule probe plugin beside this script. The live checkout is not touched.
# Usage: layer_probe_run.sh <repo> <full sha> <logdir> [observe|apply] [capture]
#   observe (default): the package behaves as it does today; every selector is compared with the proposal.
#   apply: the two selector functions return the proposed selection.
#   capture: also save every constructed model's edge list (for a current-vs-apply edge diff).
set -u
repo="$1"; sha="$2"; logdir="$3"; mode="${4:-observe}"; capture="${5:-}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clone="$HOME/.cache/claude-tmp/cl-layerprobe-${sha:0:8}"
py="$HOME/.venvs/jaxfne/bin/python"
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR="$HOME/.cache/claude-tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
date -u +%Y-%m-%dT%H:%M:%SZ
rm -rf "$clone"; mkdir -p "$logdir"
git clone -q --shared "$repo" "$clone" || exit 2
git -C "$clone" checkout -q --detach "$sha" || exit 2
echo "probe clone HEAD $(git -C "$clone" rev-parse HEAD) mode=$mode capture=${capture:-no}"
cd "$clone" || exit 2
export LAYER_PROBE_LOG="$logdir" LAYER_PROBE_MODE="$mode" PYTHONPATH="$here:$clone"
if [ "$capture" = "capture" ]; then export LAYER_PROBE_CAPTURE=1; fi
"$py" -m pytest tests -q -p no:cacheprovider -n 8 -p layer_probe_plugin > "$logdir/pytest_tests_${mode}.log" 2>&1
echo "tests rc=$?"; tail -1 "$logdir/pytest_tests_${mode}.log"
for lane in artifacts/etudes/papers/*/; do
  if ls "$lane"test_*.py >/dev/null 2>&1 || ls "$lane"*/test_*.py >/dev/null 2>&1; then
    name=$(basename "$lane")
    "$py" -m pytest "$lane" -q -p no:cacheprovider -p layer_probe_plugin > "$logdir/pytest_lane_${name}_${mode}.log" 2>&1
    echo "lane $name rc=$? $(tail -1 "$logdir/pytest_lane_${name}_${mode}.log")"
  fi
done
date -u +%Y-%m-%dT%H:%M:%SZ
rm -rf "$clone"
