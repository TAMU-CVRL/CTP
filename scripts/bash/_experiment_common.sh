# Shared definitions; source this file from the experiment-specific scripts.
set -euo pipefail
CTP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CTP_ROOT"
export CTP_PYTHON="${CTP_PYTHON:-python}"
export CTP_DATA_ROOT="${CTP_DATA_ROOT:-$CTP_ROOT/dataset}"
export CTP_PROTOCOL_ROOT="${CTP_PROTOCOL_ROOT:-$CTP_DATA_ROOT/protocols}"
export CTP_RESULTS_ROOT="${CTP_RESULTS_ROOT:-$CTP_ROOT/results/paper_reproduction}"
export CTP_SHAPENET_ROOT="${CTP_SHAPENET_ROOT:-/home/ximeng/hprc_ximeng/dataset/ctp_shapenet}"
export PYTHONPATH="$CTP_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ctp_action() {
  case "$1" in check|preflight|train|eval) ;; *) echo "Unknown action: $1" >&2; exit 2;; esac
}
ctp_domain() {
  case "$1" in nuscenes|shapenet) ;; *) echo "Unknown domain: $1" >&2; exit 2;; esac
}
ctp_methods() {
  case "$1" in
    all) methods=(pairwise symile triangle gram ctp_mask) ;;
    pairwise|symile|triangle|gram|ctp_mask|ctp_full) methods=("$1") ;;
    *) echo "Unknown method: $1" >&2; exit 2 ;;
  esac
}
ctp_run() {
  local config="$1" action="$2"; shift 2
  "$CTP_PYTHON" -u -m main.run --config "$config" --action "$action" "$@"
}
ctp_single_options() {
  local run_count="$1"; shift
  if (( run_count > 1 )); then
    for option in "$@"; do
      case "$option" in
        --resume|--checkpoint|--output|--resume=*|--checkpoint=*|--output=*)
          echo "$option requires selecting one run; use python -m main.run for individual mask variants." >&2
          exit 2 ;;
      esac
    done
  fi
}
