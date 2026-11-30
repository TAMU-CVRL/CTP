#!/usr/bin/env bash
# Usage: bash scripts/bash/eval_nuscenes_vehicle.sh [METHOD|all] [check|eval] [runner options]
source "$(dirname -- "${BASH_SOURCE[0]}")/_experiment_common.sh"
method="${1:-all}"; action="${2:-check}"
shift "$(( $# < 2 ? $# : 2 ))"
case "$action" in check|eval) ;; *) echo 'Use check or eval' >&2; exit 2;; esac
ctp_methods "$method"
ctp_single_options "${#methods[@]}" "$@"
if [[ "$action" == eval && ! -d "$CTP_PROTOCOL_ROOT/nuscenes_vehicle" ]]; then
  "$CTP_PYTHON" "$CTP_ROOT/scripts/prepare/prepare_vehicle.py" \
    --source "$CTP_PROTOCOL_ROOT/nuscenes_matched_ground01_train_eval/sweeps10/eval.jsonl" \
    --output "$CTP_PROTOCOL_ROOT/nuscenes_vehicle" --vehicle-text vehicle
fi
for method in "${methods[@]}"; do
  ctp_run "configs/main/nuscenes/$method.yaml" "$action" \
    --eval-config "$CTP_ROOT/configs/eval/nuscenes_vehicle.yaml" --no-retrieval \
    --output "$CTP_RESULTS_ROOT/${method}_nuscenes_vehicle.json" "$@"
done
