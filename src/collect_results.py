"""Copy the small result files from the Google Drive run folder into results/ of this repository.
Skips audio, feature banks, zips and saved models. Run in Colab after mounting Drive:

    !python src/collect_results.py --drive /content/drive/MyDrive/SER_rerun --out results
"""
import argparse, os, shutil

KEEP_EXT = {".csv", ".json", ".md", ".txt", ".png", ".pdf"}
SKIP_DIRS = {"data_cache", "__pycache__", ".ipynb_checkpoints"}
MAX_MB = 20

ap = argparse.ArgumentParser()
ap.add_argument("--drive", required=True, help="the SER_rerun folder in Google Drive")
ap.add_argument("--out", default="results")
a = ap.parse_args()

n, total, skipped = 0, 0, []
for sub in ["out_rav_emo_sub_take1", "leakage"]:
    root = os.path.join(a.drive, sub)
    if not os.path.isdir(root):
        print("Not found, skipped:", root); continue
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            src = os.path.join(d, f)
            if os.path.splitext(f)[1].lower() not in KEEP_EXT:
                continue
            size = os.path.getsize(src)
            if size > MAX_MB * 1e6:
                skipped.append((src, size)); continue
            dst = os.path.join(a.out, os.path.relpath(src, a.drive))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst); n += 1; total += size
print(f"Copied {n} files, {total / 1e6:.1f} MB, into {a.out}")
for s, z in skipped:
    print(f"Skipped (over {MAX_MB} MB): {s} ({z / 1e6:.1f} MB)")
print("DONE")
