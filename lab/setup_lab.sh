#!/usr/bin/env bash
# Sets up this repository on a Linux GPU workstation, with the data from its original sources.
# Needs internet but no sudo. Run from the repository root:   bash lab/setup_lab.sh
set -e
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$HOME/.local/bin" logs

echo "== Machine"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "CPU threads: $(nproc)   RAM: $(free -g | awk '/Mem:/{print $2}') GB   free disk: $(df -h . | awk 'NR==2{print $4}')"

echo "== Python 3.12 environment in .venv (uv with pip seeded, uv installed into ~/.local/bin)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# A .venv made in another folder activates that old path, so python3 and pip3 would be the system ones
grep -qF "$PWD/.venv" .venv/bin/activate 2>/dev/null || uv venv --seed --clear --python 3.12 .venv
source .venv/bin/activate
[ -x .venv/bin/pip3 ] || uv pip install pip  # a .venv made earlier without --seed has no pip3
[ "$(command -v python3)" = "$PWD/.venv/bin/python3" ] || { echo "python3 is not the .venv one"; exit 1; }
# The torch build must suit the GPU driver: CUDA 12.6 wheels need driver 560 or newer
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$DRIVER" -ge 560 ]; then
  pip3 install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
else
  pip3 install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
fi
# The other libraries at the versions behind the published results: a newer scikit-learn changes the
# random forests' scores (lab/sklearn_version_check.py). torch and torchvision are installed above.
mkdir -p "$HOME/.cache"
grep -v -E '^(torch|torchvision)==' requirements-lock.txt > "$HOME/.cache/pac-requirements-lock.txt"
pip3 install -r "$HOME/.cache/pac-requirements-lock.txt"
python3 -c "import torch; assert torch.cuda.is_available(), 'GPU not found'; print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))"

echo "== CWRU (40 recordings from engineering.case.edu)"
python3 download_data.py
[ "$(ls cwru_fault_data/*.mat | wc -l)" -eq 40 ] || { echo "CWRU download incomplete; run it again"; exit 1; }
python3 preprocess_data.py

echo "== Paderborn (about 4.8 GB of .rar archives from the Paderborn KAt data center)"
if ! command -v 7z >/dev/null; then  # standalone 7-Zip for the .rar archives
  mkdir -p "$HOME/.local/opt/7zip"
  curl -fL https://github.com/ip7z/7zip/releases/download/24.09/7z2409-linux-x64.tar.xz | tar -xJ -C "$HOME/.local/opt/7zip"
  ln -sf "$HOME/.local/opt/7zip/7zz" "$HOME/.local/bin/7z"
fi
python3 download_paderborn.py
python3 preprocess_paderborn.py

echo "== Tests"
python3 -m pytest -q tests
echo "Done. Next time:  source .venv/bin/activate   (then see lab/README.md)"
