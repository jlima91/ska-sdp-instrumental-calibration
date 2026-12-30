#!/usr/bin/env bash

#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --job-name=inst
#SBATCH --output=slurm-%j.log
#SBATCH --signal=B:INT@60

##########################################################################################

# Description
# -----------
# This script allows user to run the SKA SDP Instrumental Calibration pipeline,
# irrespective of where/how the pipeline was installed.
# This script uses 'batchlet' cli tool to manage dask cluster and monitor resources.
# The batchlet cli can be installed using the ska-sdp-exec-batchlet package.
# This script assumes that PATH and PYTHONPATH are already set appropriately.
# The script captures all stdout/stderr logs of itself and main application
# and writes them to '<output-dir>/logs/captured.log', while also mirroring them to
# stdout (which is the slurm output file when run via sbatch), unless
# --disable-stdout-logs is set.

# Usage
# -----
# The script can be executed either as a bash script (for local execution)
# or as a slurm script (in Slurm-based HPC environment)

# ENV=value [sbatch] inst.sh [--option [arg]] vis1.ms vis2.ms ...

# The measurement set (MSv2) data paths is passed as positional arguments.
# At least 1 MSv2 path must be passed.

# CLI inputs
# ----------
# (all are optional unless explictly stated as required)
#  --cmd NAME                Pipeline command. Default: ska-sdp-instrumental-calibration
#  --subcmd NAME             Pipeline subcommand. Default: run
#  --config PATH             Path to the YAML config.
#  --sky-model PATH          Path to sky model file, in SKA LSM (.csv) format
#  --sky-model-gleam PATH    Path to sky model file, in GLEAM (.dat) format
#  --cache-dir PATH          Path to the directory which the target calibration
#                            pipelines use to dump temporary visibilities.
#                            Ignored by the calibrator pipeline, which reads
#                            its inputs in place.
#  --extra-cli-args STR      Additional CLI args passed to pipeline command.
#                            Shell quoting rules apply.
#  --output-dir PATH         Root directory of the run (see 'Output layout').
#                            If PATH exists, script will find next available
#                            path which is non-existent. Defaults to $PWD/inst-run.
#  --report-dir PATH         Directory where monitoring reports are stored.
#                            Defaults to '<output-dir>/reports'
#  --temp-dir PATH           Directory where temporary files are stored.
#                            Defaults to '<output-dir>/.temp'
#  --reuse-dirs              If set, script will reuse the above directories
#                            (even if they exist), possibly overwriting content.
#  --disable-dask-cluster    Disable batchlet-managed dask cluster creation.
#  --memory-per-worker S     Dask memory_per_worker value. Default: auto.
#  --threads-per-worker N    Dask threads_per_worker value. Default: 4.
#  --enable-monitor          Enable batchlet resource monitoring.
#  --disable-stdout-logs     Do not mirror main application stdout/stderr to terminal.
#                            Logs are only written to '<output-dir>/logs/captured.log'.

# Output layout
# -------------
# All files of a run are kept inside '<output-dir>', irrespective of whether
# the script is run via sbatch or bash:
#   <output-dir>/      working directory of the application, so that any
#   │                  relative outputs land here
#   ├── output/        pipeline outputs
#   ├── reports/       monitoring and dask reports (see --report-dir)
#   ├── .temp/         temporary files (see --temp-dir)
#   └── logs/
#       ├── captured.log       stdout/stderr logs of the script and the
#       │                      application
#       ├── slurm-jobinfo.txt  'scontrol show job' output, saved on exit (sbatch only)
#       ├── slurm-jobinfo.json full 'sacct --json' record of the job, saved on
#       │                      exit (sbatch only)
#       └── slurm-output.log   copy of the slurm output file, made on exit
#                              (sbatch only, unless sbatch --output already
#                              points into this directory)
# Relative input paths are resolved against the directory the script is
# started from. Paths inside --extra-cli-args are passed as is, so use
# absolute paths there.

##########################################################################################

set -euo pipefail

# ::: Helper functions :::
# NOTE: Copied from scripts/dev/_utils.sh, so that this script is
# self-contained. Keep both copies in sync when changing them.

# Log '1|time|src|func#line|TYPE|msg' to stderr; TYPE: INFO|WARN|ERROR.
log() {
  local type="INFO"
  case "$1" in
  INFO | WARN | ERROR)
    type="$1"
    shift
    ;;
  esac
  local message="$*"
  local timestamp
  timestamp="$(date '+%Y-%m-%d %H:%M:%S')"
  local src="${BASH_SOURCE[1]:-inline}"
  src="${src##*/}"
  local func="${FUNCNAME[1]:-main}"
  local line="${BASH_LINENO[0]:-0}"
  local reset="" c_proto="" c_time="" c_src="" c_loc="" c_type=""
  if [[ -t 2 ]]; then
    reset=$'\033[0m'
    c_proto=$'\033[0;90m' # grey
    c_time=$'\033[0;36m'  # cyan
    c_src=$'\033[0;94m'   # bright blue
    c_loc=$'\033[0;35m'   # magenta
    case "$type" in
    INFO) c_type=$'\033[0;32m' ;;  # green
    WARN) c_type=$'\033[0;33m' ;;  # yellow
    ERROR) c_type=$'\033[0;31m' ;; # red
    esac
  fi
  printf '%s%s%s|%s%s%s|%s%s%s|%s%s#%s%s|%s%s%s|%s\n' \
    "$c_proto" "1" "$reset" \
    "$c_time" "$timestamp" "$reset" \
    "$c_src" "$src" "$reset" \
    "$c_loc" "$func" "$line" "$reset" \
    "$c_type" "$type" "$reset" \
    "$message" >&2
}

# Print the help text: comment lines between the two '####...' markers.
print_help() {
  sed -nE '/^#{32,}$/,/^#{32,}$/p' "${BASH_SOURCE[-1]}" |
    sed '1d;$d;s/^# \{0,1\}//'
}

# Print the help text, through $PAGER (less -FX) when stdout is a tty.
usage_paged() {
  if [[ -t 1 ]]; then
    print_help | ${PAGER:-less -FX}
  else
    print_help
  fi
}

# Log a command-line error, point to --help, and exit with 1.
usage_error() {
  log ERROR "$*"$'\n'"Run '$(basename "${BASH_SOURCE[-1]}") --help' for usage."
  exit 1
}

# Add a numeric suffix to the dir in variable $1 until it does not exist.
unique_dir() {
  local -n unique_dir_ref="$1"
  local suffix
  if [[ -e "$unique_dir_ref" ]]; then
    log WARN "Directory: ${unique_dir_ref@Q} already exists. Creating a new one."
    for ((suffix = 1; ; suffix++)); do
      if [[ ! -e "$unique_dir_ref-$suffix" ]]; then
        break
      fi
    done
    unique_dir_ref="$unique_dir_ref-$suffix"
    log "New directory: ${unique_dir_ref@Q}"
  fi
}

# Log the resolved executable path of each given command.
log_command_paths() {
  local command_name command_path
  for command_name in "$@"; do
    command_path="$(command -v "$command_name" || true)"
    if [[ -n "$command_path" ]]; then
      log "Command: ${command_name@Q} resolved to ${command_path@Q}"
    else
      log WARN "Command: ${command_name@Q} was not found in PATH"
    fi
  done
}

# Log the sorted names (not values) of all exported environment variables.
log_exported_env_names() {
  local exported_env_names
  mapfile -t exported_env_names < <(compgen -e | sort)
  log "Exported environment variables passed to subprocess: $(join_array exported_env_names ', ')"
}

# Print the elements of array $1, quoted, joined by $2 (default: space).
join_array() {
  if [ "$#" -lt 1 ]; then
    log ERROR "requires an array name."
    return 1
  fi
  local -n arr_ref="$1"
  local delimiter="${2:- }"
  local elem joined=""
  for elem in "${arr_ref[@]}"; do
    joined+="${elem@Q}${delimiter}"
  done
  printf '%s' "${joined%"$delimiter"}"
}

# Split string $2 into array $1 like a shell, without any expansion.
split_args() {
  if [ "$#" -lt 2 ]; then
    log ERROR "requires an array name and a string."
    return 1
  fi
  local -n split_args_ref="$1"
  local split_args_string="$2"
  mapfile -d '' -t split_args_ref < <(xargs -r printf '%s\0' <<<"$split_args_string")
  wait "$!"
}

# Log the main SLURM_* variables of the current job that are set.
log_slurm_job_vars() {
  local var
  local message="Run script executed as SLURM job, with:"
  for var in SLURM_JOB_ID SLURM_JOB_NAME SLURM_JOB_PARTITION \
    SLURM_JOB_NUM_NODES SLURM_JOB_NODELIST; do
    [[ -v "$var" ]] || continue
    message+=$'\n  '"${var}=${!var@Q}"
  done
  log "$message"
}

# Print the current job's slurm output file path, if it can be found.
slurm_out_file() {
  scontrol show job "$SLURM_JOB_ID" 2>/dev/null |
    grep -oP '^\s*StdOut=\K.*' || true
}

# Save slurm job info (txt, json) and output log into dir $1; no logs.
save_slurm_job_info() {
  if [ "$#" -lt 1 ]; then
    log ERROR "requires a log directory."
    return 1
  fi
  local log_dir="$1"
  local out_file
  scontrol show job "$SLURM_JOB_ID" >"$log_dir/slurm-jobinfo.txt" 2>&1 || true
  sacct -j "$SLURM_JOB_ID" --json >"$log_dir/slurm-jobinfo.json" 2>/dev/null || true
  out_file="$(slurm_out_file)"
  if [[ -f "$out_file" &&
    "$(realpath -- "$(dirname -- "$out_file")")" != "$(realpath -- "$log_dir")" ]]; then
    cp "$out_file" "$log_dir/slurm-output.log"
  fi
}

# Log and set save_slurm_job_info "$1" as the EXIT trap (replaces any).
setup_save_slurm_job_info() {
  if [ "$#" -lt 1 ]; then
    log ERROR "requires a log directory."
    return 1
  fi
  local log_dir="$1"
  local out_file
  out_file="$(slurm_out_file)"
  local info_file="$log_dir/slurm-jobinfo.txt"
  local info_json_file="$log_dir/slurm-jobinfo.json"
  log "Slurm job details will be stored at ${info_file@Q}" \
    "and ${info_json_file@Q} on exit"
  if [[ ! -f "$out_file" ]]; then
    log WARN "Slurm output file not found, it will not be copied to ${log_dir@Q}"
  elif [[ "$(realpath -- "$(dirname -- "$out_file")")" == "$(realpath -- "$log_dir")" ]]; then
    log "Slurm output file ${out_file@Q} is already in ${log_dir@Q}"
  else
    log "Slurm output file ${out_file@Q} will be copied to ${log_dir@Q}/slurm-output.log on exit"
  fi
  trap "save_slurm_job_info ${log_dir@Q}" EXIT
}

# ::: Signal handling :::

# function to trap signals
handle_signal() {
  local sig="${1:-INT}"
  local pid="${2:-}"
  # Safely check and kill the explicit PID passed as $2
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    log WARN Sending signal "$sig" to PID "$pid"
    kill "-$sig" "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
  fi
}

# ::: CLI arguments :::

# Capture the invocation before the arg-parsing loop shifts "$@" away.
invocation_args=("$0" "$@")

cmd="ska-sdp-instrumental-calibration"
subcmd="run"
config_path=""
sky_model=""
sky_model_gleam=""
cache_dir=""
extra_cli_args=""
root_dir="$(builtin pwd)/inst-run"
default_output_dir="output"  # Relative to root_dir.
default_report_dir="reports" # Relative to root_dir.
default_temp_dir=".temp"     # Relative to root_dir.
default_log_dir="logs"       # Relative to root_dir.
report_dir=""
temp_dir=""
reuse_dirs=False
disable_dask_cluster=False
memory_per_worker="auto"
threads_per_worker="4"
enable_monitor=False
disable_stdout_logs=False
ms_paths=()

while [[ "$#" -gt 0 ]]; do
  case "$1" in
  --cmd)
    cmd=${2:?Missing value for --cmd}
    shift 2
    ;;
  --subcmd)
    subcmd=${2:?Missing value for --subcmd}
    shift 2
    ;;
  --config)
    config_path=${2:?Missing value for --config}
    shift 2
    ;;
  --sky-model)
    sky_model=${2:?Missing value for --sky-model}
    shift 2
    ;;
  --sky-model-gleam)
    sky_model_gleam=${2:?Missing value for --sky-model-gleam}
    shift 2
    ;;
  --cache-dir)
    cache_dir=${2:?Missing value for --cache-dir}
    shift 2
    ;;
  --extra-cli-args)
    extra_cli_args=${2:?Missing value for --extra-cli-args}
    shift 2
    ;;
  --output-dir)
    root_dir=${2:?Missing value for --output-dir}
    shift 2
    ;;
  --report-dir)
    report_dir=${2:?Missing value for --report-dir}
    shift 2
    ;;
  --temp-dir)
    temp_dir=${2:?Missing value for --temp-dir}
    shift 2
    ;;
  --reuse-dirs)
    reuse_dirs=True
    shift
    ;;
  --disable-dask-cluster)
    disable_dask_cluster=True
    shift
    ;;
  --memory-per-worker)
    memory_per_worker=${2:?Missing value for --memory-per-worker}
    shift 2
    ;;
  --threads-per-worker)
    threads_per_worker=${2:?Missing value for --threads-per-worker}
    [[ "$threads_per_worker" =~ ^[0-9]+$ ]] ||
      usage_error "--threads-per-worker must be an integer, got: ${threads_per_worker@Q}"
    shift 2
    ;;
  --enable-monitor)
    enable_monitor=True
    shift
    ;;
  --disable-stdout-logs)
    disable_stdout_logs=True
    shift
    ;;
  --help | -h)
    usage_paged
    exit 0
    ;;
  --)
    shift
    while [[ "$#" -gt 0 ]]; do
      ms_paths+=("$1")
      shift
    done
    ;;
  -*)
    usage_error "Unknown option: $1"
    ;;
  *)
    ms_paths+=("$1")
    shift
    ;;
  esac
done

if [[ "${#ms_paths[@]}" -lt 1 ]]; then
  usage_error "At least one measurement set path must be passed as positional arg."
fi

# Only the target pipelines (ska-sdp-instrumental-target-*) have a cache
if [[ -n "$cache_dir" && "$(basename "$cmd")" != *-target-* ]]; then
  ignored_cache_dir="$cache_dir"
  cache_dir=""
fi

# ::: Early log buffer :::

# Until captured.log is set up, buffer all output in a temp file, and replay it
# afterwards so that captured.log is complete. Original stdout is kept on fd 3.
# If the script exits before that, the buffer is replayed to fd 3.
early_log_file="$(mktemp)"
exec 3>&1 >"$early_log_file" 2>&1
trap 'cat "$early_log_file" >&3; rm -f "$early_log_file"' EXIT

# ::: Directories :::

# The application runs inside root_dir, so make user given paths absolute.
# -m: paths may not exist yet (e.g. output dirs), -s: keep symlinks as given.
for path_var in root_dir report_dir temp_dir config_path sky_model \
  sky_model_gleam cache_dir; do
  if [[ -n "${!path_var}" ]]; then
    printf -v "$path_var" '%s' "$(realpath -m -s -- "${!path_var}")"
  fi
done
for i in "${!ms_paths[@]}"; do
  ms_paths[i]="$(realpath -m -s -- "${ms_paths[i]}")"
done

if [[ $reuse_dirs == False ]]; then unique_dir root_dir; fi

# Sub-directories of a new root_dir can't exist yet, so only explicitly given
# report/temp dirs (which may be outside root_dir) need a unique name.
if [[ -n "$report_dir" && $reuse_dirs == False ]]; then unique_dir report_dir; fi
report_dir=${report_dir:-"${root_dir}/${default_report_dir}"}

if [[ -n "$temp_dir" && $reuse_dirs == False ]]; then unique_dir temp_dir; fi
temp_dir=${temp_dir:-"${root_dir}/${default_temp_dir}"}

output_dir="${root_dir}/${default_output_dir}"
log_dir="${root_dir}/${default_log_dir}"

mkdir -p "$root_dir" "$output_dir" "$report_dir" "$temp_dir" "$log_dir"

# ::: Captured log :::

captured_log_file="$log_dir/captured.log"

if [[ "$disable_stdout_logs" == True ]]; then
  log "Disabling terminal output.. if required monitor ${captured_log_file@Q} file.." >&3
  exec >"$captured_log_file" 2>&1
else
  # tee ignores INT/TERM, so that logs written during shutdown are not lost
  exec > >(trap '' INT TERM; exec tee "$captured_log_file" >&3) 2>&1
fi

trap - EXIT
cat "$early_log_file"
rm -f "$early_log_file"
exec 3>&-

# ::: Run details :::

log "Captured stdout/stderr logs are stored at: ${captured_log_file@Q}"

if [[ -n "${ignored_cache_dir:-}" ]]; then
  log WARN "Ignoring --cache-dir ${ignored_cache_dir@Q}: ${cmd@Q} does not use a cache"
fi

log "Output paths are set to:
  root_dir=${root_dir@Q}
  output_dir=${output_dir@Q}
  report_dir=${report_dir@Q}
  temp_dir=${temp_dir@Q}
  log_dir=${log_dir@Q}"

script_copy_path="$temp_dir/$(basename "${BASH_SOURCE[0]}")"
cp "${BASH_SOURCE[0]}" "$script_copy_path"
log "A copy of run script is stored at: ${script_copy_path@Q}"

log "Run script invocation command: $(join_array invocation_args)"

# ::: SLURM job details :::

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  log_slurm_job_vars
  setup_save_slurm_job_info "$log_dir"
fi

# ::: Dask config :::

# set dask config
export DASK_CONFIG="${temp_dir}/dask_custom_config.yaml"

cat <<EOF >"$DASK_CONFIG"
temporary-directory: "${temp_dir}"
distributed:
  comm:
    timeouts:
      connect: '600s'
      tcp: '900s'
  scheduler:
    worker-ttl: '15 minutes'
EOF

# ::: Batchlet config :::

# Generate and store batchlet's config
batchlet_config_path="${temp_dir}/batchlet_config_inst.json"

# The pipeline command, as an array, so that no value is split or expanded
command=("$cmd" "$subcmd" --output "$output_dir" --no-unique-output-subdir)
if [[ -n "$config_path" ]]; then
  command+=(--config "$config_path")
fi
if [[ -n "$cache_dir" ]]; then
  command+=(--set parameters.target_load_data.cache_directory "$cache_dir")
fi
if [[ -n "$sky_model" ]]; then
  command+=(--set parameters.predict_vis.lsm_csv_path "$sky_model")
fi
if [[ -n "$sky_model_gleam" ]]; then
  command+=(--set parameters.predict_vis.gleamfile "$sky_model_gleam")
fi
if [[ -n "$extra_cli_args" ]]; then
  extra_args=()
  split_args extra_args "$extra_cli_args" ||
    usage_error "Could not split --extra-cli-args: ${extra_cli_args@Q}"
  command+=("${extra_args[@]}")
fi
command+=("${ms_paths[@]}")


BATCHLET_CONFIG_PATH="$batchlet_config_path" \
  DISABLE_DASK_CLUSTER="$disable_dask_cluster" ENABLE_MONITOR="$enable_monitor" \
  THREADS_PER_WORKER="$threads_per_worker" MEMORY_PER_WORKER="$memory_per_worker" \
  TEMP_DIR="$temp_dir" REPORT_DIR="$report_dir" \
  python3 - "${command[@]}" <<'EOF'
import json, os, sys

env = os.environ
config = {"command": sys.argv[1:]}
if env["DISABLE_DASK_CLUSTER"] != "True":
    config["dask_params"] = {
        "threads_per_worker": int(env["THREADS_PER_WORKER"]),
        "memory_per_worker": env["MEMORY_PER_WORKER"],
        "worker_scratch_directory": env["TEMP_DIR"],
        "use_entry_node": True,
        "dask_cli_option": "--dask-scheduler",
        "dask_report_dir": env["REPORT_DIR"],
    }
if env["ENABLE_MONITOR"] == "True":
    config["monitor"] = {"resources": {"level": 0, "save_dir": env["REPORT_DIR"]}}
config["generate_reports_on_failure"] = True
with open(env["BATCHLET_CONFIG_PATH"], "w") as f:
    json.dump(config, f, indent=2)
EOF

log "Batchlet's JSON config is stored at: ${batchlet_config_path@Q}"

log_command_paths "$cmd" batchlet

log_exported_env_names

# ::: Run application :::

# Run inside root_dir, so that relative outputs of the application land there
cd "$root_dir"
log "Working directory set to: ${root_dir@Q}"

log 'Running application via batchlet...'

echo $'\n-----------------------------------\n'

(
  trap - INT TERM
  exec batchlet run "$batchlet_config_path"
) &
pid=$!

trap "handle_signal INT $pid" INT
trap "handle_signal TERM $pid" TERM

set +e
time wait "$pid"
exit_code=$?
set -e

trap - INT TERM

echo $'\n-----------------------------------\n'

if [[ "$exit_code" -eq 0 ]]; then
  log "Application finished successfully."
else
  log ERROR "Application failed with exit code: $exit_code"
fi

exit "$exit_code"
