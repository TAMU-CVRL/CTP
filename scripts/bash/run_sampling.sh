#!/usr/bin/env bash
# Usage: bash scripts/bash/run_sampling.sh [128|512|2048|8192|all] [ACTION] [runner options]
source "$(dirname -- "${BASH_SOURCE[0]}")/_experiment_common.sh"
count="${1:-all}"; action="${2:-check}"
shift "$(( $# < 2 ? $# : 2 ))"
ctp_action "$action"
case "$count" in
  all) counts=(128 512 2048 8192) ;;
  128|512|2048|8192) counts=("$count") ;;
  *) echo "Unknown candidate count: $count" >&2; exit 2 ;;
esac
ctp_single_options "${#counts[@]}" "$@"
for count in "${counts[@]}"; do
  ctp_run "configs/ablations/sampling/ctp_mask_k${count}_s42.yaml" "$action" "$@"
done
