# --- 9b. Edited-region mIoU (mIoU_M) — run after section 9; uses files already saved ---
# Compares methods only inside the edit mask M, so preserved photo pixels do not inflate the score.
import numpy as np, pandas as pd, json
from PIL import Image
rows = {}
for m in [x for x in ALL if x != "cn_orig"]:
    cm = np.zeros((19, 19), np.int64)
    for iid in IDS:
        target = np.array(L(iid, "after", None))
        mask = np.array(L(iid, "mask", "L")) > 127
        pred = np.array(Image.open(f"{OUT}/seg/{m}/{iid}.png"))
        t = target.copy(); t[~mask] = 255          # ignore everything outside M
        cm += sr.confusion(pred, t)
    rows[m] = 100 * sr.miou_from_confusion(cm)[0]
print({k: round(v, 2) for k, v in rows.items()})
json.dump(rows, open(f"{OUT}/miou_edited_region.json", "w"), indent=1)
