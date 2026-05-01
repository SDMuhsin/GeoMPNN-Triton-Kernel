#!/usr/bin/env bash
# diagnose_cc_torch.sh — find a torch version that supports Blackwell (sm_120).
#
# We currently have torch 2.1.1+computecanada from the wheelhouse, which only
# supports sm_60..sm_86 (max Ampere). The cluster's GPUs are RTX PRO 6000
# Blackwell (sm_120), so any GPU op fails with "no kernel image is available
# for execution on the device".
#
# Blackwell support:
#   - CUDA 12.8+ has SASS for sm_120
#   - PyTorch 2.6 had beta Blackwell; PyTorch 2.7 made it stable
#
# This probe enumerates:
#   (a) every torch wheel in the CC wheelhouse (any cp311 builds besides 2.1.1?)
#   (b) every torch-related system module (e.g. `pytorch/2.7`)
#   (c) which CUDA versions are available as system modules
#
# Read-only. Run from project root.
#
# Usage:
#   bash scripts/diagnose_cc_torch.sh > /tmp/diagnose_cc_torch.log 2>&1
#   cat /tmp/diagnose_cc_torch.log

set -o pipefail

section() { printf '\n========== %s ==========\n' "$1"; }

section "0. environment + GPU"
echo "host:    $(hostname)"
echo "date:    $(date)"
echo "python:  $(command -v python) ($(python -V 2>&1))"
echo "venv:    ${VIRTUAL_ENV:-NOT-ACTIVATED}"
echo
echo "--- nvidia-smi -L (full GPU type) ---"
nvidia-smi -L 2>&1 | head -20
echo
echo "--- nvidia-smi (driver + cuda runtime version) ---"
nvidia-smi 2>&1 | head -10

section "1. wheelhouse: ALL torch wheels (any cp version)"
for p in \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/x86-64-v3 \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/generic \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/generic
do
  [[ -d "$p" ]] || continue
  matches=$(ls -1 "$p" 2>/dev/null | grep -E '^torch-' || true)
  if [[ -n "$matches" ]]; then
    echo "--- $p ---"
    echo "$matches" | sort -V | tail -30
  fi
done

section "2. wheelhouse: cp311 torch wheels specifically"
for p in \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/x86-64-v3 \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/generic \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/generic
do
  [[ -d "$p" ]] || continue
  matches=$(ls -1 "$p" 2>/dev/null | grep -E '^torch-.*cp311' || true)
  if [[ -n "$matches" ]]; then
    echo "--- $p (cp311) ---"
    echo "$matches" | sort -V
  fi
done

section "3. wheelhouse: torchvision/torchaudio/torch_geometric extensions for cp311"
for p in \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/x86-64-v3 \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/generic \
  /cvmfs/soft.computecanada.ca/custom/python/wheelhouse/generic
do
  [[ -d "$p" ]] || continue
  matches=$(ls -1 "$p" 2>/dev/null | grep -E '^(torchvision|torchaudio|torch[-_]scatter|torch[-_]sparse|torch[-_]cluster|torch[-_]spline_conv|pyg[-_]lib|torch[-_]geometric)-.*cp311' || true)
  if [[ -n "$matches" ]]; then
    echo "--- $p ---"
    echo "$matches" | sort -V | head -30
  fi
done

section "4. system modules: pytorch + cuda + cudnn"
echo "--- module spider pytorch ---"
module spider pytorch 2>&1 | head -80
echo
echo "--- module avail (filtered to torch/pytorch/cuda/cudnn) ---"
module --terse avail 2>&1 | grep -iE '^(pytorch|cuda|cudnn|nccl)' | head -40

section "5. what does CC pip's --no-index resolution say?"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "--- pip index versions torch (asks pip what versions are reachable) ---"
  pip index versions torch 2>&1 | head -10 || true
  echo
  echo "--- pip install --no-index --dry-run 'torch>2.1.1' ---"
  pip install --no-index --dry-run "torch>2.1.1" 2>&1 | head -20 || true
fi

section "6. supported torch CUDA arch list (current install)"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  python -c "
import torch
print('torch:', torch.__version__)
print('cuda runtime:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
print('arch_list:', torch.cuda.get_arch_list())
print('device_capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'N/A')
print('device_name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"
fi

section "DONE"
