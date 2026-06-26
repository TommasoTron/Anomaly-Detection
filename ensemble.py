#!/usr/bin/env python3
"""
Usage:
   python scripts/ensemble.py
"""
from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)

_ROOT = Path(__file__).parent
SOURCES = [
   ("9093.zip", 0.93),
   ("submission_ensemble_s1_085_patchcore_015.zip",          0.07),
   
]

OUT_DIR     = "outputs/ensemble"
#CALIB_LO    = 1
#CALIB_HI    = 99
SCORE_POWER = 1


def q8rle_decode(s: str) -> np.ndarray:
   t = s.split()
   h, w = int(t[1]), int(t[2])
   if len(t) <= 3:
       return np.zeros((h, w), dtype=np.float32)
   vals = np.array(t[3::2], dtype=np.uint8)
   lens = np.array(t[4::2], dtype=np.int64)
   flat = np.repeat(vals, lens).reshape(w, h).T
   return flat.astype(np.float32) / 255.0


def q8rle_encode(x: np.ndarray) -> str:
   q = np.clip(np.rint(np.asarray(x, np.float32) * 255), 0, 255).astype(np.uint8)
   h, w = q.shape
   flat = q.T.reshape(-1)
   if flat.size == 0:
       return f"q8rle {h} {w}"
   cuts   = np.flatnonzero(flat[1:] != flat[:-1]) + 1
   starts = np.r_[0, cuts]
   ends   = np.r_[cuts, flat.size]
   parts  = ["q8rle", str(h), str(w)]
   for v, n in zip(flat[starts], ends - starts):
       parts += [str(int(v)), str(int(n))]
   return " ".join(parts)


def load_submission(path: Path) -> dict[str, np.ndarray]:
   maps: dict[str, np.ndarray] = {}
   if path.suffix == ".zip":
       with zipfile.ZipFile(path) as zf:
           csv_name = next(n for n in zf.namelist() if n.endswith(".csv"))
           with zf.open(csv_name) as raw:
               import io
               f = io.TextIOWrapper(raw, newline="")
               for row in csv.DictReader(f):
                   maps[row["ID"]] = q8rle_decode(row["Label"])
   else:
       with path.open(newline="") as f:
           for row in csv.DictReader(f):
               maps[row["ID"]] = q8rle_decode(row["Label"])
   return maps


def main():
   root    = Path(_ROOT).resolve()
   out_dir = root / OUT_DIR
   out_dir.mkdir(parents=True, exist_ok=True)

   # Load available submissions
   loaded: list[tuple[dict[str, np.ndarray], float, str]] = []
   for rel_path, weight in SOURCES:
       p = root / rel_path
       if not p.exists():
           print(f"  [skip] {rel_path}  (not found)")
           continue
       print(f"  [load] {rel_path}  weight={weight}")
       loaded.append((load_submission(p), weight, rel_path))

   if not loaded:
       print("No submissions found. Exiting.")
       return

   total_weight = sum(w for _, w, _ in loaded)
   print(f"\nEnsembling {len(loaded)} models  (total weight={total_weight:.2f})\n")

   # Gather all IDs from first source
   all_ids = list(loaded[0][0].keys())

   # Weighted average per pixel map
   ensemble: dict[str, np.ndarray] = {}
   for sid in all_ids:
       acc = None
       wsum = 0.0
       for maps, w, name in loaded:
           smap = maps.get(sid)
           if smap is None:
               print(f"  [warn] {sid} missing in {name}")
               continue
           acc   = smap * w if acc is None else acc + smap * w
           wsum += w
       ensemble[sid] = (acc / wsum).astype(np.float32) if acc is not None else np.zeros((224, 224), np.float32)

   # Global calibration + power curve
   #all_v = np.concatenate([v.ravel() for v in ensemble.values()])
   #lo = float(np.percentile(all_v, CALIB_LO))
   #hi = float(np.percentile(all_v, CALIB_HI))
   #print(f"Calibrate  lo={lo:.4f}  hi={hi:.4f}")
   #if hi > lo:
   #    for sid in ensemble:
   #        s = (np.clip(ensemble[sid], lo, hi) - lo) / (hi - lo)
   #        ensemble[sid] = np.power(s, SCORE_POWER).astype(np.float32)

   # Write submission
   csv_path = out_dir / "submission.csv"
   zip_path = out_dir / "submission.zip"
   with csv_path.open("w", newline="") as f:
       w = csv.DictWriter(f, fieldnames=["ID", "Label"])
       w.writeheader()
       for sid, smap in ensemble.items():
           w.writerow({"ID": sid, "Label": q8rle_encode(smap)})

   with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
       zf.write(csv_path, arcname="submission.csv")

   print(f"\nCSV : {csv_path}")
   print(f"ZIP : {zip_path}")
   print(f"IDs : {len(ensemble)}")
   mean_score = float(np.mean([v.mean() for v in ensemble.values()]))
   print(f"Mean score after ensemble+calib: {mean_score:.4f}")


if __name__ == "__main__":
   main()
