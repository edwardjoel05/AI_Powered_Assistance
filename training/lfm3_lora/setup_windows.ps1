# One-time setup on a Windows PC with NVIDIA GPUs. No admin rights needed.
#   powershell -ExecutionPolicy Bypass -File setup_windows.ps1
# Installs uv (a Python installer) in your user folder, Python 3.11 + PyTorch for this
# GPU driver + transformers/peft in .\venv, downloads LFM3-VL-2B (~5 GB) to .\hf, and
# runs a short load test. Run it from the lfm3_lora folder.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:HF_HOME = "$PSScriptRoot\hf"

Write-Host "== GPUs"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
$cuda = (nvidia-smi | Select-String "CUDA Version: (\d+)\.(\d+)").Matches[0]
$cudaNum = [int]($cuda.Groups[1].Value + $cuda.Groups[2].Value)
Write-Host "driver supports CUDA $($cuda.Groups[1].Value).$($cuda.Groups[2].Value)"
# RTX Pro 6000 (Blackwell) needs the CUDA 12.8 build of PyTorch.
if ($cudaNum -ge 128) { $idx = "cu128" } elseif ($cudaNum -ge 126) { $idx = "cu126" } else { $idx = "cu124" }

Write-Host "== Python environment"
$uv = "$HOME\.local\bin\uv.exe"
if (-not (Test-Path $uv)) { powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex" }
if (-not (Test-Path ".\venv")) { & $uv venv --python 3.11 .\venv }
$py = ".\venv\Scripts\python.exe"
function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
& $uv pip install --python $py torch torchvision --index-url "https://download.pytorch.org/whl/$idx"
Assert-Ok "torch install"
# No -U here: upgrading would swap the CUDA torch for PyPI's CPU-only Windows build.
& $uv pip install --python $py transformers peft accelerate pillow huggingface_hub safetensors sentencepiece numpy
Assert-Ok "transformers/peft install"
& $py -c "import torch, torchvision, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else 1)"
Assert-Ok "CUDA check (torch can't see the GPU; is it the CPU-only build?)"

Write-Host "== model download + load test"
& $py check_model.py
Assert-Ok "model load test"
Write-Host "== done. Next (in this folder):"
Write-Host '  $env:HF_HOME = "$PWD\hf"; $env:CUDA_VISIBLE_DEVICES = "0"'
Write-Host '  .\venv\Scripts\python.exe train_lora.py --data data --out runs\smoke --max-steps 20'
