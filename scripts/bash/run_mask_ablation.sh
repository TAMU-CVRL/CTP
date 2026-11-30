#!/usr/bin/env bash
# Usage: bash scripts/bash/run_mask_ablation.sh [DOMAIN] [METHOD|all] [ACTION] [runner options]
# Run full then masked variants for the four joint scorers.
source "$(dirname -- "${BASH_SOURCE[0]}")/_experiment_common.sh"
domain="${1:-nuscenes}"; method="${2:-all}"; action="${3:-check}"
shift "$(( $# < 3 ? $# : 3 ))"
ctp_domain "$domain"; ctp_action "$action"
case "$method" in
  all) methods=(symile triangle gram ctp) ;;
  symile|triangle|gram|ctp) methods=("$method") ;;
  *) echo "Unknown joint scorer: $method" >&2; exit 2 ;;
esac
ctp_single_options "$(( ${#methods[@]} * 2 ))" "$@"
for method in "${methods[@]}"; do
  if [[ "$method" == ctp ]]; then
    ctp_run "configs/main/$domain/ctp_full.yaml" "$action" "$@"
    ctp_run "configs/main/$domain/ctp_mask.yaml" "$action" "$@"
  else
    ctp_run "configs/main/$domain/$method.yaml" "$action" "$@"
    ctp_run "configs/ablations/mask_scorers/$domain/${method}_mask.yaml" "$action" "$@"
  fi
done
