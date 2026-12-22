# Build triagelm_kaggle.zip: the code, the Hinglish data and the original Qwen adapter (for the "before" numbers).
# Upload it to Kaggle as a Dataset, then run notebooks/train_kaggle.ipynb there.
#   powershell -ExecutionPolicy Bypass -File scripts\make_kaggle_zip.ps1
Set-Location (Split-Path $PSScriptRoot -Parent)
$stage = Join-Path $env:TEMP "triagelm_kaggle"
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $stage | Out-Null
foreach ($p in "src", "app", "tests", "hinglish", "requirements.txt", "README.md") { Copy-Item -Recurse $p $stage }
New-Item -ItemType Directory -Force "$stage\results\lora" | Out-Null
Copy-Item -Recurse results\lora\adapter "$stage\results\lora\"
Copy-Item results\lora\*.json, results\lora\*.npy "$stage\results\lora\"
Get-ChildItem $stage -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Compress-Archive -Path "$stage\*" -DestinationPath triagelm_kaggle.zip -Force
Remove-Item -Recurse -Force $stage
"Created triagelm_kaggle.zip ({0:N1} MB)" -f ((Get-Item triagelm_kaggle.zip).Length / 1MB)
