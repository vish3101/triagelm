"""Build triagelm_kaggle.zip: the code, the Hinglish data and the original Qwen adapter (for the "before" numbers).

Upload it to Kaggle as a Dataset, then run notebooks/train_kaggle.ipynb there.
    python scripts/make_kaggle_zip.py
Uses forward slashes inside the zip: Kaggle rejects names with backslashes, which
Windows PowerShell's Compress-Archive writes.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["src", "app", "tests", "hinglish", "requirements.txt", "README.md",
           "results/lora/adapter", *[str(p.relative_to(ROOT)) for p in (ROOT / "results/lora").glob("*.json")],
           *[str(p.relative_to(ROOT)) for p in (ROOT / "results/lora").glob("*.npy")]]

out = ROOT / "triagelm_kaggle.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        p = ROOT / item
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
        for f in files:
            if "__pycache__" in f.parts:
                continue
            z.write(f, f.relative_to(ROOT).as_posix())
bad = [n for n in zipfile.ZipFile(out).namelist() if "\\" in n]
print(f"Created {out.name} ({out.stat().st_size / 1e6:.1f} MB), {len(zipfile.ZipFile(out).namelist())} files, backslash names: {len(bad)}")
