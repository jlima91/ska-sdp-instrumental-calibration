#!/usr/bin/env bash

##########################################################################################

# Description
# -----------
# Compares the RM fit variants on one HPC node, in a single slurm job. Runs the
# full pipeline on a measurement set, once per variant and repeat.
# Everything runs one after the other, so that timings do not affect each other.

# Usage
# -----
# 1. Check out the spike branch on the HPC platform.
# 2. Edit the configuration below. All values can also be set from the
#    environment.
# 3. Execute as bash, NOT with sbatch. The script submits itself:
#      bash scripts/benchmark/rm_single_block/run_hpc.sh
#
# Try it first with a short run:
#      REPEATS=1 SKY_MODEL=/path/to/sky.csv INPUT_MS=/path/to/small.ms bash .../run_hpc.sh
# Set LOCAL=true to run on this machine, without slurm and modules.

##########################################################################################

set -euo pipefail

# ::: CONFIGURATION :::

# Calibrator measurement set, required
export INPUT_MS="${INPUT_MS:-}"
# Sky model in SKA LSM (.csv) format, required
export SKY_MODEL="${SKY_MODEL:-}"
# Results are written to a new directory in here. Use a shared file system
# with space for a copy of the visibilities.
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD}"
# Directory with visibilities cached by an earlier run, to skip the conversion
# of INPUT_MS. Missing visibilities are added to it, and it is never deleted.
# Leave empty to use a temporary cache in the results directory.
export CACHE_DIR="${CACHE_DIR:-}"

PARTITION="${PARTITION:-hpc8a-96xl-ond}"
# Extra sbatch options, e.g. "--time 04:00:00"
SBATCH_OPTIONS="${SBATCH_OPTIONS:-}"

# Each variant runs REPEATS times
export PIPELINE_VARIANTS="${PIPELINE_VARIANTS:-baseline numpy}"
export REPEATS="${REPEATS:-3}"
# Threads of the "threads" variant
export INST_RM_THREADS="${INST_RM_THREADS:-8}"
# "auto" lets batchlet divide the memory of the node
export MEMORY_PER_WORKER="${MEMORY_PER_WORKER:-auto}"

export LOCAL="${LOCAL:-false}"

############################### NO NEED TO EDIT BELOW THIS ###############################

# slurm runs a copy of this script, so keep the path of the original
if [[ -z "${RM_REPOROOT:-}" ]]; then
  here="$(cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")" && pwd)"
  RM_REPOROOT="$(cd -- "$here/../../.." && pwd)"
  export RM_REPOROOT
fi
source "$RM_REPOROOT/scripts/dev/_utils.sh"
BENCH="$RM_REPOROOT/scripts/benchmark/rm_single_block"

# ::: Submit :::

if [[ -z "${RM_RUN_DIR:-}" ]]; then
  [[ -d "$INPUT_MS" ]] || { log ERROR "Not found: INPUT_MS=$INPUT_MS"; exit 1; }
  [[ -f "$SKY_MODEL" ]] || { log ERROR "Not found: SKY_MODEL=$SKY_MODEL"; exit 1; }
  INPUT_MS="$(realpath -- "$INPUT_MS")"
  SKY_MODEL="$(realpath -- "$SKY_MODEL")"
  if [[ -n "$CACHE_DIR" ]]; then
    [[ -d "$CACHE_DIR" ]] || { log ERROR "Not found: CACHE_DIR=$CACHE_DIR"; exit 1; }
    CACHE_DIR="$(realpath -- "$CACHE_DIR")"
    log "Using visibility cache: $CACHE_DIR"
  fi

  RM_RUN_DIR="$(realpath -m -- "$OUTPUT_ROOT")/rm-benchmark-$(date +%Y%m%d-%H%M%S)"
  export RM_RUN_DIR
  mkdir -p "$RM_RUN_DIR"
  log "Results will be in: $RM_RUN_DIR"

  if [[ "$LOCAL" == true ]]; then
    exec bash "${BASH_SOURCE[0]}"
  fi
  read -ra extra <<<"$SBATCH_OPTIONS"
  exec sbatch --partition "$PARTITION" --nodes 1 --exclusive --no-requeue \
    --job-name inst-rm-single-block --output "$RM_RUN_DIR/slurm-%j.log" \
    --export ALL "${extra[@]}" "${BASH_SOURCE[0]}"
fi

# ::: Environment, inside the job :::

if [[ "$LOCAL" != true ]]; then
  # The system profile may use unset variables
  set +eu
  source /etc/profile
  set -eu
  load_env_modules ska-sdp-spack \
    py-ska-sdp-benchmark-monitor \
    py-ska-sdp-exec-batchlet \
    py-ska-sdp-instrumental-calibration
fi

# Use the code of this branch, instead of the installed release
export PYTHONPATH="$RM_REPOROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$RM_REPOROOT/scripts/bin:$PATH"

python3 - <<'EOF'
import os
from pathlib import Path

from ska_sdp_instrumental_calibration.xarray_processors import (
    rotation_measures_block as module,
)

path = Path(module.__file__).resolve()
root = Path(os.environ["RM_REPOROOT"]).resolve()
assert path.is_relative_to(root), f"Wrong code is used: {path}"
print(f"Using {path}")
EOF

lscpu >"$RM_RUN_DIR/lscpu.txt"
git -C "$RM_REPOROOT" rev-parse HEAD >"$RM_RUN_DIR/git-revision.txt" || true
cp "$BENCH/pipeline.yaml" "$RM_RUN_DIR/"

# ::: Pipeline runs :::

run_pipeline() {
  local variant="$1" name="$2"
  log "Pipeline run: $name"
  INST_RM_VARIANT="$variant" bash "$RM_REPOROOT/scripts/user/inst.sh" \
    --config "$RM_RUN_DIR/pipeline.yaml" \
    --sky-model "$SKY_MODEL" \
    --cache-dir "$cache_dir" \
    --output-dir "$RM_RUN_DIR/pipeline/$name" \
    --memory-per-worker "$MEMORY_PER_WORKER" \
    --threads-per-worker "4" \
    --enable-monitor --disable-stdout-logs \
    -- "$INPUT_MS"
}

own_cache_dir="$RM_RUN_DIR/pipeline/cache"
cache_dir="${CACHE_DIR:-$own_cache_dir}"
mkdir -p "$RM_RUN_DIR/pipeline"
# Converts the measurement set into the cache, unless CACHE_DIR already has
# it. Later runs only read the cache.
# Not used in the comparison.
run_pipeline baseline warmup
for ((repeat = 1; repeat <= REPEATS; repeat++)); do
  for variant in $PIPELINE_VARIANTS; do
    run_pipeline "$variant" "$variant-$repeat"
  done
done
python3 "$BENCH/compare_pipeline.py" "$RM_RUN_DIR/pipeline" |
  tee "$RM_RUN_DIR/pipeline/summary.md"
# Only the temporary cache is removed, never a CACHE_DIR given by the user
rm -rf "$own_cache_dir"

log "Finished. Results are in: $RM_RUN_DIR"
