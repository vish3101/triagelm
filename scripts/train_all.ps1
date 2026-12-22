# Train the three models on Banking77 + Hinglish, one after another (an 8 GB laptop can only fit one at a time),
# then calibrate and pick routing thresholds for each. Logs go to results/<folder>/train_stdout.log.
#   powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
$py = ".\venv\Scripts\python.exe"
$runs = @(
  @{ out = "results/mmbert";        args = @("--model", "jhu-clsp/mmBERT-small",        "--epochs", "3", "--lr", "5e-4") },
  @{ out = "results/modernbert";    args = @("--model", "answerdotai/ModernBERT-base",  "--epochs", "3", "--lr", "5e-4") },
  @{ out = "results/qwen_hinglish"; args = @("--model", "Qwen/Qwen3-0.6B-Base",         "--epochs", "2", "--lr", "3e-4") }
)
foreach ($r in $runs) {
  New-Item -ItemType Directory -Force $r.out | Out-Null
  Write-Output "$(Get-Date -Format s) START $($r.out)"
  & $py -m src.train_lora @($r.args) --out $r.out --hinglish *> "$($r.out)/train_stdout.log"
  if ($LASTEXITCODE -ne 0) { Write-Output "$(Get-Date -Format s) FAILED $($r.out) exit=$LASTEXITCODE"; continue }
  & $py -m src.calibrate --logits-dir $r.out *> "$($r.out)/calibrate_stdout.log"
  & $py -m src.cascade --logits-dir $r.out *> "$($r.out)/cascade_stdout.log"
  Remove-Item -Recurse -Force "$($r.out)/checkpoints" -ErrorAction SilentlyContinue
  Write-Output "$(Get-Date -Format s) DONE $($r.out)"
}
