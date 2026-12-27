import sys, time
import numpy as np, cv2
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import street_redesign as sr

H, W = 384, 768

def synthetic_scene():
    lab = np.full((H, W), sr.SKY, np.uint8)
    lab[:200] = sr.SKY
    lab[60:260, :] = sr.BUILDING
    vx, vy = W // 2, 170
    road = np.array([[vx - 10, vy], [vx + 10, vy], [W - 60, H], [60, H]])
    sw_l = np.array([[vx - 10, vy], [vx - 25, vy], [0, H - 20], [0, H], [60, H]])
    sw_r = np.array([[vx + 10, vy], [vx + 25, vy], [W, H - 20], [W, H], [W - 60, H]])
    cv2.fillPoly(lab, [sw_l], sr.SIDEWALK)
    cv2.fillPoly(lab, [sw_r], sr.SIDEWALK)
    cv2.fillPoly(lab, [road], sr.ROAD)
    cv2.rectangle(lab, (300, 250), (380, 300), sr.CAR, -1)
    cv2.circle(lab, (100, 150), 40, sr.VEG, -1)
    return lab

lab = synthetic_scene()
photo = cv2.GaussianBlur(sr.render_cityscapes(lab), (5, 5), 0)
t = time.time()
after, inter, log = sr.redesign(lab, seed=3)
print("time", round(time.time() - t, 3), log)
for k, n in sr.INTERVENTIONS.items():
    print(n, int((inter == k).sum()))
assert (after[lab == sr.CAR] == sr.CAR).all(), "car overwritten"
em = sr.edit_mask(lab, after, inter)
edge = sr.edge_control(photo, after, inter, em)
ade = sr.render_ade(after, inter)
naive = sr.render_naive_v1(after, inter)
# metrics on a fake 'generated' image = ADE render (sanity)
cm = sr.confusion(after, after); print("self mIoU", sr.miou_from_confusion(cm)[0])
print("IF", sr.intervention_fidelity(after, inter))
gen = sr.render_cityscapes(after)
print("BF1", sr.boundary_f1(gen, sr.label_boundaries(after)))
print("IBR", sr.intervention_boundary_recall(cv2.cvtColor(edge, cv2.COLOR_RGB2BGR), inter))
print("zebra contrast", sr.zebra_contrast(edge, inter))
# colour roundtrip test with jpeg noise
cs = sr.render_cityscapes(lab)
ok, buf = cv2.imencode(".jpg", cs, [cv2.IMWRITE_JPEG_QUALITY, 75])
back = sr.colour_to_trainids(cv2.imdecode(buf, 1))
print("colour roundtrip acc", (back == lab).mean())
row1 = np.concatenate([sr.render_cityscapes(lab), sr.render_cityscapes(after)], 1)
row2 = np.concatenate([ade, edge], 1)
row3 = np.concatenate([naive, np.stack([em * 255] * 3, -1).astype(np.uint8)], 1)
cv2.imwrite("/home/claude/work/test_vis.png", cv2.cvtColor(np.concatenate([row1, row2, row3], 0), cv2.COLOR_RGB2BGR))
