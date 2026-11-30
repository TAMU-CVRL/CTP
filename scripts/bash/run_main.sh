#!/usr/bin/env bash
# Usage: bash scripts/bash/run_main.sh [nuscenes|shapenet] [METHOD|all] [ACTION] [runner options]
source "$(dirname -- "${BASH_SOURCE[0]}")/_experiment_common.sh"
domain="${1:-nuscenes}"; method="${2:-all}"; action="${3:-check}"
shift "$(( $# < 3 ? $# : 3 ))"
ctp_domain "$domain"; ctp_action "$action"; ctp_methods "$method"
ctp_single_options "${#methods[@]}" "$@"
for method in "${methods[@]}"; do
  ctp_run "configs/main/$domain/$method.yaml" "$action" "$@"
done
