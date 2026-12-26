# Sourced by the job scripts: loads a gcc module recent enough for torch.compile, which builds C++20 code (the system
# compiler of Rocky 8 is too old). gcc 11 is preferred: kernels built by a newer gcc can need a newer libstdc++ than the
# one Python has loaded. No effect on a machine without environment modules.
set +euo pipefail                      # `module` does not support strict mode
AVAIL=$(module -t avail gcc 2>&1 | grep -E '^gcc/[0-9]' | sort -V)
GCC_MOD=$(echo "$AVAIL" | grep -E '^gcc/11' | tail -1)
[ -z "$GCC_MOD" ] && GCC_MOD=$(echo "$AVAIL" | tail -1)
[ -n "$GCC_MOD" ] && module load "$GCC_MOD" > /dev/null 2>&1
set -euo pipefail
