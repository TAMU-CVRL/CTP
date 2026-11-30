#!/usr/bin/env bash
# Install the recorded paper stack. --check-only prints the plan without changes.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
env_name=ctp
with_data=false; with_caption=false; with_legacy=false; skip_flash=false; check_only=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) [[ $# -ge 2 ]] || { echo '--env requires a name' >&2; exit 2; }; env_name="$2"; shift 2 ;;
    --with-data) with_data=true; shift ;;
    --with-caption) with_caption=true; shift ;;
    --with-legacy) with_legacy=true; shift ;;
    --skip-flash-attn) skip_flash=true; shift ;;
    --check-only) check_only=true; shift ;;
    --help|-h)
      echo 'Usage: bash scripts/bash/setup_env.sh [--env NAME] [--with-data] [--with-caption] [--with-legacy] [--skip-flash-attn] [--check-only]'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
requirements=(base litept-cu126)
if [[ "$with_data" == true ]]; then requirements+=(data); fi
if [[ "$with_caption" == true ]]; then requirements+=(caption); fi
if [[ "$with_legacy" == true ]]; then requirements+=(legacy); fi
for name in "${requirements[@]}"; do
  [[ -f "$ROOT/requirements/$name.txt" ]] || { echo "Missing requirements/$name.txt" >&2; exit 2; }
done
echo "Environment: $env_name (Python 3.10)"
echo 'PyTorch 2.11.0 / torchvision 0.26.0 / CUDA 12.6 builds'
printf 'Requirements: %s
' "${requirements[*]}"
if [[ "$skip_flash" == false ]]; then echo 'FlashAttention 2.8.3 (matching CUDA toolkit/compiler required)'; fi
if [[ "$check_only" == true ]]; then echo 'Plan only; no installation.'; exit 0; fi
command -v conda >/dev/null || { echo 'conda is required' >&2; exit 1; }
eval "$(conda shell.bash hook)"
# Use conda's JSON inventory to match environment names exactly.
if ! conda env list --json | python -c 'import json,pathlib,sys; names=[pathlib.Path(p).name for p in json.load(sys.stdin)["envs"]]; sys.exit(0 if sys.argv[1] in names else 1)' "$env_name"; then
  conda create -y -n "$env_name" python=3.10
fi
conda activate "$env_name"
python -c 'import sys; assert sys.version_info[:2] == (3,10), "The recorded stack requires Python 3.10"'
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
for name in "${requirements[@]}"; do
  python -m pip install -r "$ROOT/requirements/$name.txt"
done
if [[ "$skip_flash" == false ]]; then
  python -m pip install flash-attn==2.8.3 --no-build-isolation
fi
echo "Setup complete. Activate with: conda activate $env_name"
echo 'No model weights downloaded, data constructed, or training launched.'
