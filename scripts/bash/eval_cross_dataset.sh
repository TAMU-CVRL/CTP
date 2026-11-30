#!/usr/bin/env bash
# Usage: bash scripts/bash/eval_cross_dataset.sh [METHOD|all] [kitti_tracking|waymo|all] [check|eval] [runner options]
source "$(dirname -- "${BASH_SOURCE[0]}")/_experiment_common.sh"
method="${1:-all}"; target="${2:-all}"; action="${3:-check}"
shift "$(( $# < 3 ? $# : 3 ))"
case "$action" in check|eval) ;; *) echo 'Use check or eval' >&2; exit 2;; esac
ctp_methods "$method"
case "$target" in
  all) targets=(kitti_tracking waymo) ;;
  kitti_tracking|waymo) targets=("$target") ;;
  *) echo "Unknown target: $target" >&2; exit 2 ;;
esac
ctp_single_options "$(( ${#methods[@]} * ${#targets[@]} ))" "$@"
for method in "${methods[@]}"; do
  for target in "${targets[@]}"; do
    ctp_run "configs/main/nuscenes/$method.yaml" "$action" \
      --eval-config "$CTP_ROOT/configs/eval/$target.yaml" --no-retrieval \
      --output "$CTP_RESULTS_ROOT/${method}_${target}.json" "$@"
  done
done
