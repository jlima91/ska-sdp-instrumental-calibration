#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# _utils.sh — Shared bash utilities for dev runner scripts.
#
# NOTE: scripts/user/inst.sh keeps a copy of the functions it needs, so
# that it is self-contained. Keep both copies in sync when changing them.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# log
#
# Prints a structured log line to stderr in the format:
#   1|{timestamp}|{bash_source}|{function_name}#{line_number}|TYPE|message
# The line is colour-coded only when stderr is a terminal, so that log files
# stay plain.
#
# Args:
#   $1 : type (optional) — one of INFO, WARN, ERROR. Defaults to INFO.
#   $@ : message — the remaining arguments are joined to form the message.
#
# Example:
#   log "Starting up"
#   log WARN "Cache dir not set"
#   log ERROR "Failed to activate venv"
# ---------------------------------------------------------------------------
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
  local src="${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}"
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

# ---------------------------------------------------------------------------
# print_help
#
# Prints the help text of the top-level script: the comment lines between
# its two marker lines (32 or more '#'), with the leading '# ' removed.
#
# Example:
#   print_help
# ---------------------------------------------------------------------------
print_help() {
  # BASH_SOURCE[-1] is the script that was run, not this library.
  sed -nE '/^#{32,}$/,/^#{32,}$/p' "${BASH_SOURCE[-1]}" |
    sed '1d;$d;s/^# \{0,1\}//'
}

# ---------------------------------------------------------------------------
# usage_paged
#
# Prints the help text (see print_help) through $PAGER (default: less -FX)
# when stdout is a terminal, and directly otherwise.
#
# Example:
#   usage_paged
# ---------------------------------------------------------------------------
usage_paged() {
  if [[ -t 1 ]]; then
    # PAGER may hold options, e.g. "less -R", so split it into words
    # shellcheck disable=SC2086
    print_help | ${PAGER:-less -FX}
  else
    print_help
  fi
}

# ---------------------------------------------------------------------------
# usage_error
#
# Logs a command-line error, points to --help of the top-level script, and
# exits with 1.
#
# Args:
#   $@ : message — joined to form the error message.
#
# Example:
#   usage_error "Unknown option: $1"
# ---------------------------------------------------------------------------
usage_error() {
  log ERROR "$*"$'\n'"Run '$(basename "${BASH_SOURCE[-1]}") --help' for usage."
  exit 1
}

# ---------------------------------------------------------------------------
# unique_dir
#
# Finds the next available directory name by appending a numeric suffix when
# the requested directory already exists.
#
# Args:
#   $1 : variable_name — name of the caller variable containing the directory
#                        path, passed by reference.
#
# Side effects:
#   - Updates the caller's directory variable with the unique path.
#
# Example:
#   output_dir="/path/to/output"
#   unique_dir output_dir
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# log_command_paths
#
# Logs the resolved executable path for each supplied command. This records
# which executable is selected by the current PATH.
#
# Args:
#   $@ : command names to resolve.
#
# Example:
#   log_command_paths command1 command2
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# log_exported_env_names
#
# Logs the sorted names (not the values) of all exported environment
# variables, i.e. the ones that subprocesses inherit.
#
# Example:
#   log_exported_env_names
# ---------------------------------------------------------------------------
log_exported_env_names() {
  local exported_env_names
  # Read by join_array through a nameref, which shellcheck cannot follow.
  # shellcheck disable=SC2034
  mapfile -t exported_env_names < <(compgen -e | sort)
  log "Exported environment variables passed to subprocess: $(join_array exported_env_names ', ')"
}

# ---------------------------------------------------------------------------
# log_slurm_job_vars
#
# Logs the main SLURM_* variables of the current job, the ones that are set.
#
# Example:
#   log_slurm_job_vars
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# slurm_out_file
#
# Prints the path of the slurm output file (sbatch --output) of the current
# job, or nothing if it cannot be found.
#
# Example:
#   out_file="$(slurm_out_file)"
# ---------------------------------------------------------------------------
slurm_out_file() {
  scontrol show job "$SLURM_JOB_ID" 2>/dev/null |
    grep -oP '^\s*StdOut=\K.*' || true
}

# ---------------------------------------------------------------------------
# save_slurm_job_info
#
# Saves the details of the current slurm job into a directory, as text for
# humans ('slurm-jobinfo.txt') and as JSON for scripts ('slurm-jobinfo.json'),
# and copies the slurm output file there ('slurm-output.log'), unless it is
# missing or already in that directory. Anything slurm writes later is
# missing, so call it as late as possible, e.g. from an EXIT trap (see
# setup_save_slurm_job_info). Writes no logs, so it is safe in a trap.
#
# Args:
#   $1 : log_dir — existing directory that receives the files.
#
# Example:
#   save_slurm_job_info "$log_dir"
# ---------------------------------------------------------------------------
save_slurm_job_info() {
  if [ "$#" -lt 1 ]; then
    log ERROR "requires a log directory."
    return 1
  fi

  local log_dir="$1"
  local out_file

  scontrol show job "$SLURM_JOB_ID" >"$log_dir/slurm-jobinfo.txt" 2>&1 || true

  # Full sacct record as JSON, for scripts. Left empty if '--json' fails.
  sacct -j "$SLURM_JOB_ID" --json >"$log_dir/slurm-jobinfo.json" 2>/dev/null || true

  out_file="$(slurm_out_file)"
  if [[ -f "$out_file" &&
    "$(realpath -- "$(dirname -- "$out_file")")" != "$(realpath -- "$log_dir")" ]]; then
    cp "$out_file" "$log_dir/slurm-output.log"
  fi
}

# ---------------------------------------------------------------------------
# setup_save_slurm_job_info
#
# Logs where save_slurm_job_info will write, and registers it as the EXIT
# trap. Replaces any EXIT trap set before.
#
# Args:
#   $1 : log_dir — directory passed on to save_slurm_job_info.
#
# Example:
#   setup_save_slurm_job_info "$log_dir"
# ---------------------------------------------------------------------------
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

  # Expand log_dir now: the trap runs after this function has returned.
  # shellcheck disable=SC2064
  trap "save_slurm_job_info ${log_dir@Q}" EXIT
}

# ---------------------------------------------------------------------------
# format_env_kv
#
# Formats a single KEY=VALUE pair with colour-coding, masking the value for
# potentially large keys (PATH, PYTHONPATH, LD_LIBRARY_PATH). Shared by
# format_and_print_cmd and multi_line_colored_env so both render env vars
# identically.
#
# Args:
#   $1 : key
#   $2 : value
#
# Output:
#   Prints the formatted "KEY=VALUE" string to stdout (no trailing newline).
#
# Example:
#   format_env_kv PATH "/usr/bin:/bin"
# ---------------------------------------------------------------------------
format_env_kv() {
  local key="$1"
  local value="$2"

  local reset=$'\033[0m'
  local c_key=$'\033[1;33m'    # bold yellow
  local c_eq=$'\033[0;37m'     # white
  local c_val=$'\033[0;33m'    # yellow
  local c_hidden=$'\033[1;31m' # bold red
  local mask_keys="^(PATH|PYTHONPATH|LD_LIBRARY_PATH)$"
  local formatted_value

  if [[ "$key" =~ $mask_keys ]]; then
    formatted_value="${c_hidden}[HIDDEN]${reset}"
  else
    formatted_value="${c_val}${value@Q}${reset}"
  fi

  printf '%s%s%s%s=%s%s' \
    "$c_key" "$key" "$reset" \
    "$c_eq" "$reset" \
    "$formatted_value"
}

# ---------------------------------------------------------------------------
# multi_line_colored_env
#
# Outputs the current process environment (`env`), one colour-coded, masked
# KEY=VALUE pair per line (see format_env_kv) to the stdout
#
# Example:
#   multi_line_colored_env
# ---------------------------------------------------------------------------
multi_line_colored_env() {
  local line key value formatted
  local output=""

  while IFS= read -r line; do
    key="${line%%=*}"
    value="${line#*=}"
    formatted="$(format_env_kv "$key" "$value")"
    output+="${formatted}"$'\n'
  done < <(env)

  printf '%s' "${output%$'\n'}"
}

# ---------------------------------------------------------------------------
# ask_user_confirmation
#
# Prompts the user for a yes/no response (y/N) on /dev/tty.
# Returns 0 for yes and 1 for no or missing input.
#
# Args:
#   $1 : message — prompt text without the [y/N] suffix.
#
# Example:
#   if ask_user_confirmation "Create venv?"; then
#     echo "yes"
#   fi
# ---------------------------------------------------------------------------
ask_user_confirmation() {
  if [ "$#" -ne 1 ]; then
    log ERROR "requires one prompt message argument."
    return 1
  fi

  local message="$1"
  local response

  printf '\n%s [y/N]: ' "$message" >/dev/tty || {
    log WARN "No terminal available to prompt for confirmation; treating as 'no'."
    return 1
  }
  read -r response </dev/tty || {
    log WARN "No user input available; treating as 'no'."
    return 1
  }
  printf '\n'

  case "$response" in
  [yY][eE][sS] | [yY])
    return 0
    ;;
  *)
    return 1
    ;;
  esac
}

# ---------------------------------------------------------------------------
# join_array
#
# Quotes each element of an array (with ${elem@Q}) and joins them with the
# given delimiter.
#
# Args:
#   $1 : array_name — name of the caller's array variable, passed by
#                     reference.
#   $2 : delimiter (optional) — defaults to a single space.
#
# Output:
#   Prints the joined string to stdout (no trailing newline).
#
# Example:
#   modules=(py-foo py-bar)
#   joined="$(join_array modules)"
#   joined="$(join_array modules ', ')"
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# split_args
#
# Splits a string into words like a shell does, honouring quotes and
# backslashes. Unlike eval, it does not run $(...) or `...`, nor expand
# variables or globs.
#
# Args:
#   $1 : array_name — name of the caller's array variable that receives the
#                     words, passed by reference.
#   $2 : string     — the string to split.
#
# Returns:
#   1 if the string cannot be split, e.g. on an unmatched quote.
#
# Example:
#   split_args extra_args "--set a.b 'x y'" ||
#     usage_error "Could not split the arguments"
# ---------------------------------------------------------------------------
split_args() {
  if [ "$#" -lt 2 ]; then
    log ERROR "requires an array name and a string."
    return 1
  fi

  local -n split_args_ref="$1"
  local split_args_string="$2"

  # xargs splits like a shell and prints each word NUL-terminated. It runs
  # in a process substitution, so 'wait $!' gives its exit code.
  # The caller reads the result through the nameref, which shellcheck
  # cannot follow.
  # shellcheck disable=SC2034
  mapfile -d '' -t split_args_ref < <(xargs -r printf '%s\0' <<<"$split_args_string")
  wait "$!"
}

# ---------------------------------------------------------------------------
# load_spack_modules
#
# Unloads any active Spack packages, activates the given Spack environment,
# and optionally loads a list of named packages.
#
# Args:
#   $1 : spack_root      — absolute path to the Spack installation root
#                          (the directory containing bin/spack).
#   $2 : spack_env_path  — absolute path to the Spack environment to activate.
#   $@ : modules         — one or more Spack package specs to load after
#                          environment activation.
#
# Example:
#   load_spack_modules /opt/spack /path/to/env \
#       py-ska-sdp-exec-batchlet py-ska-sdp-instrumental-calibration
# ---------------------------------------------------------------------------
load_spack_modules() {
  if [ "$#" -lt 3 ]; then
    log ERROR "requires a spack_root, spack_env_path, and at least 1 module."
    return 1
  fi

  local spack_root="$1"
  local spack_env_path="$2"
  shift 2
  local modules=("$@")

  eval "$("${spack_root}/bin/spack" unload --sh --all)"
  eval "$("${spack_root}/bin/spack" env activate --sh "$spack_env_path")"

  log INFO "Spack loading: $(join_array modules)"
  eval "$("${spack_root}/bin/spack" load --sh "${modules[@]}")"
}

# ---------------------------------------------------------------------------
# load_env_modules
#
# Purges all loaded environment modules, then loads the specified modules
# using the system `module` command. Exits the calling script on failure.
#
# Args:
#   $@ : modules — one or more module names to load (required).
#
# Example:
#   load_env_modules ska-sdp-spack py-ska-sdp-instrumental-calibration
# ---------------------------------------------------------------------------
load_env_modules() {
  if [ "$#" -eq 0 ]; then
    log ERROR "requires at least one module."
    return 1
  fi

  local modules=("$@")

  module purge
  log INFO "Loading modules: $(join_array modules)"
  module -s load "${modules[@]}" || {
    log ERROR "module load failed!"
    exit 1
  }
}

# ---------------------------------------------------------------------------
# activate_python_environment
#
# Deactivates any currently active Python virtual environment, then sources
# the activate script for the given one.
#
# Args:
#   $1 : venv_path — absolute path to the virtual environment root.
#
# Side effects:
#   - Deactivates the previously active venv, if any.
#   - Activates the venv (modifies PATH and VIRTUAL_ENV in the caller).
#
# Example:
#   activate_python_environment "${REPOROOT}/.venv"
# ---------------------------------------------------------------------------
activate_python_environment() {
  if [ "$#" -lt 1 ]; then
    log ERROR "requires a venv path."
    return 1
  fi

  local venv_path="$1"

  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    log INFO "Deactivating: ${VIRTUAL_ENV@Q}"
    if declare -F deactivate >/dev/null; then
      deactivate
    else
      # venv was activated in a parent shell: the `deactivate` function is
      # not inherited, so drop its bin dir from PATH and unset its vars.
      local venv_bin="${VIRTUAL_ENV}/bin"
      PATH=":${PATH}:"
      PATH="${PATH//:${venv_bin}:/:}"
      PATH="${PATH#:}"
      PATH="${PATH%:}"
      export PATH
      unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT
      hash -r
    fi
  fi

  log INFO "Activating: ${venv_path@Q}"
  source "${venv_path}/bin/activate"
}

# ---------------------------------------------------------------------------
# append_env_var
#
# Appends a key=value string to an env-var array that will later be passed
# to `env -i` when constructing the final command.
# If value is not passed, it checks whether a variable with same name as key is defined,
# and if defined, considers its value.
# If the variable is not defined, returns without modifying the array.
#
# Args:
#   $1 : array_name — name of the caller's array variable (passed by reference).
#   $2 : key — a KEY string, can refer to an existing bash variable.
#   $3 : value - Optional value to assign. Can override key's existing value.
#
# Example:
#   declare -a app_env_vars=()
#   append_env_var app_env_vars HOME
#   append_env_var app_env_vars KEY value
# ---------------------------------------------------------------------------
append_env_var() {
  if [[ "$#" -lt 2 ]]; then
    log ERROR "requires an array name and KEY argument."
    return 1
  fi

  local -n env_ref="$1"
  local key="$2"
  local value

  if [[ "$#" -gt 2 ]]; then
    value="$3"
  elif [[ -v "$key" ]]; then
    value="${!key}"
  else
    return 0
  fi

  env_ref+=("$key=$value")
}

# ---------------------------------------------------------------------------
# append_cli_opt_from_var
#
# Appends a flag and its value to a CLI-options array only when the named
# variable is set (even if empty). Does nothing if the variable is unset.
#
# Args:
#   $1 : array_name  — name of the caller's array variable (passed by reference).
#   $2 : var_name    — name of the variable whose value supplies the flag argument.
#   $3 : flag        — the CLI flag string (e.g. --cache-dir).
#
# Example:
#   declare -a opt_cli_opt=()
#   CACHE_DIR="/tmp/cache"
#   append_cli_opt_from_var opt_cli_opt CACHE_DIR --cache-dir
#   # opt_cli_opt now contains: (--cache-dir /tmp/cache)
# ---------------------------------------------------------------------------
append_cli_opt_from_var() {
  if [ "$#" -ne 3 ]; then
    log ERROR "requires an array name, variable name, and flag."
    return 1
  fi

  local -n opt_ref="$1"
  local var_name="$2"
  local flag="$3"

  if [[ -v "$var_name" ]]; then
    opt_ref+=("$flag" "${!var_name}")
  fi
}

# ---------------------------------------------------------------------------
# format_and_print_cmd
#
# Formats a command array with ANSI colour coding and prints it to stdout.
#
# Args:
#   $1 : array_name — name of the caller's array variable (passed by reference)
#                     holding the full command to execute.
#
# Example:
#   full_cmd=(command subcmd --option1 value)
#   formatted="$(format_and_print_cmd full_cmd)"
#   log "Command to be executed:"$'\n'"$formatted"
# ---------------------------------------------------------------------------
format_and_print_cmd() {
  local -n _cmd_ref="$1"

  local C_RESET=$'\033[0m'
  local C_CMD=$'\033[1;32m'  # bold green
  local C_FLAG=$'\033[1;36m' # bold cyan
  local C_VAL=$'\033[0;37m'  # white

  local printable_cmd=""
  local arg escaped_arg key val is_first=1

  for arg in "${_cmd_ref[@]}"; do
    if [[ "$arg" == *=* && "$arg" != -* ]]; then
      key="${arg%%=*}"
      val="${arg#*=}"
      escaped_arg="$(format_env_kv "$key" "$val")"
    elif [[ "$arg" == -* ]]; then
      escaped_arg="${C_FLAG}${arg@Q}${C_RESET}"
    elif [[ "$is_first" -eq 1 ]]; then
      escaped_arg="${C_CMD}${arg@Q}${C_RESET}"
      is_first=0
    else
      escaped_arg="${C_VAL}${arg@Q}${C_RESET}"
    fi

    if [[ "$arg" == -* ]]; then
      printable_cmd+=$'\n  '"$escaped_arg "
    else
      printable_cmd+="$escaped_arg "
    fi
  done

  printf '%s' "$printable_cmd"
}

# ---------------------------------------------------------------------------
# confirm_and_exec
#
# Prompts the user for confirmation (y/N) on /dev/tty and, on approval,
# replaces the current process with the given command via `exec`.
# The script exits with code 1 if the user declines.
#
# Args:
#   $1 : array_name — name of the caller's array variable (passed by reference)
#                     holding the full command to execute.
#   $2 : assume_yes — optional; "true" skips the prompt (launchers' --yes flag).
#
# Example:
#   confirm_and_exec final_full_cmd
#   confirm_and_exec final_full_cmd true
# ---------------------------------------------------------------------------
confirm_and_exec() {
  local -n _cmd_ref="$1"
  local assume_yes="${2:-false}"

  if [[ "$assume_yes" == true ]]; then
    log INFO "--yes given; skipping confirmation."
    log INFO "Executing..."
    exec "${_cmd_ref[@]}"
  fi

  if ask_user_confirmation 'Do you want to proceed?'; then
    log INFO "Executing..."
    exec "${_cmd_ref[@]}"
  else
    log WARN "Execution cancelled."
    exit 1
  fi
}
