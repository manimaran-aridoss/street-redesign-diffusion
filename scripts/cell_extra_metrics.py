# ---- Extra cell (run after section 9, before zipping) ----
# Writes miou_edited_region.json (mIoU inside the edit mask) and
# per_class_iou.json (per-class IoU for every method) into OUT.
import json, numpy as np
from PIL import Image

pc = {"classes": sr.CS_NAMES}
miou_m = {}
for m in ALL:
    cm_full = np.zeros((19, 19), np.int64); cm_mask = np.zeros((19, 19), np.int64)
    for iid in IDS:
        tgt = np.array(L(iid, "lab" if m in ("real", "cn_orig") else "after", None))
        pred = np.array(Image.open(f"{OUT}/seg/{m}/{iid}.png"))
        cm_full += sr.confusion(pred, tgt)
        if m not in ("real", "cn_orig"):
            mask = np.array(L(iid, "mask", "L")) > 127
            t = tgt.copy(); t[~mask] = 255
            cm_mask += sr.confusion(pred, t)
    _, iou = sr.miou_from_confusion(cm_full)
    pc[m] = [None if np.isnan(v) else float(v) for v in iou]
    if m not in ("real", "cn_orig"):
        miou_m[m] = 100 * sr.miou_from_confusion(cm_mask)[0]
json.dump(pc, open(f"{OUT}/per_class_iou.json", "w"), indent=1)
json.dump(miou_m, open(f"{OUT}/miou_edited_region.json", "w"), indent=1)
print("mIoU inside edit mask:", {k: round(v, 1) for k, v in miou_m.items()})
