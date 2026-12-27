"""
street_redesign.py
------------------
Core (GPU-free) logic for segmentation-driven procedural street redesign.

Label convention: Cityscapes *trainIds* (0..18, 255 = ignore).
    0 road, 1 sidewalk, 2 building, 3 wall, 4 fence, 5 pole, 6 traffic light,
    7 traffic sign, 8 vegetation, 9 terrain, 10 sky, 11 person, 12 rider,
    13 car, 14 truck, 15 bus, 16 train, 17 motorcycle, 18 bicycle

Every edit also writes an *intervention layer* (uint8, same size):
    0 none, 1 sidewalk widening, 2 street tree, 3 cycle lane,
    4 street lamp, 5 zebra crossing
so that interventions without a native class (cycle lane, zebra crossing)
are still tracked for rendering and evaluation.
"""
from __future__ import annotations

import numpy as np
import cv2

# ----------------------------------------------------------------------------
# Class definitions and palettes
# ----------------------------------------------------------------------------
CS_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole",
            "traffic light", "traffic sign", "vegetation", "terrain", "sky",
            "person", "rider", "car", "truck", "bus", "train", "motorcycle",
            "bicycle"]
N_CLASSES = 19
IGNORE = 255
ROAD, SIDEWALK, BUILDING, WALL, FENCE, POLE, TLIGHT, TSIGN, VEG, TERRAIN, SKY, \
    PERSON, RIDER, CAR, TRUCK, BUS, TRAIN, MOTO, BIKE = range(19)
DYNAMIC = [PERSON, RIDER, CAR, TRUCK, BUS, TRAIN, MOTO, BIKE]

# Cityscapes visualisation palette (trainId order)
CS_PALETTE = np.array([
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156),
    (190, 153, 153), (153, 153, 153), (250, 170, 30), (220, 220, 0),
    (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100),
    (0, 0, 230), (119, 11, 32)], dtype=np.uint8)

# Official Cityscapes labelId -> trainId (gtFine_labelIds.png)
LABELID_TO_TRAINID = np.full(256, IGNORE, dtype=np.uint8)
for _lid, _tid in {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7,
                   21: 8, 22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14,
                   28: 15, 31: 16, 32: 17, 33: 18}.items():
    LABELID_TO_TRAINID[_lid] = _tid

# ADE20K colours (mmsegmentation palette, used to train ControlNet-Seg).
ADE = {
    "wall": (120, 120, 120), "building": (180, 120, 120), "sky": (6, 230, 230),
    "tree": (4, 200, 3), "road": (140, 140, 140), "grass": (4, 250, 7),
    "sidewalk": (235, 255, 7), "person": (150, 5, 61), "earth": (120, 120, 70),
    "car": (0, 102, 200), "fence": (255, 184, 6), "signboard": (255, 5, 153),
    "path": (255, 31, 0), "bus": (255, 0, 245), "truck": (255, 0, 20),
    "streetlight": (0, 71, 255), "pole": (51, 0, 255), "minibike": (163, 0, 255),
    "bicycle": (255, 245, 0), "traffic light": (41, 0, 255), "plant": (204, 255, 4),
}
# Cityscapes trainId -> ADE20K class name
CS_TO_ADE = ["road", "sidewalk", "building", "wall", "fence", "pole",
             "traffic light", "signboard", "tree", "grass", "sky", "person",
             "person", "car", "truck", "bus", "bus", "minibike", "bicycle"]

INTERVENTIONS = {1: "sidewalk widening", 2: "street trees", 3: "cycle lane",
                 4: "street lamps", 5: "zebra crossing"}
# Class a segmenter should predict inside each intervention (for evaluation)
INTERVENTION_EXPECTED = {1: SIDEWALK, 2: VEG, 3: ROAD, 4: POLE, 5: ROAD}
# How each intervention is drawn in the ADE20K conditioning map
DEFAULT_INTERVENTION_ADE = {1: "sidewalk", 2: "tree", 3: "road",
                            4: "streetlight", 5: "road"}


# ----------------------------------------------------------------------------
# Conversions
# ----------------------------------------------------------------------------
def labelids_to_trainids(label_ids: np.ndarray) -> np.ndarray:
    return LABELID_TO_TRAINID[label_ids]


def colour_to_trainids(seg_rgb: np.ndarray, max_dist: float = 60.0) -> np.ndarray:
    """Map a (possibly JPEG-compressed) Cityscapes colour map to trainIds by
    nearest palette colour; pixels farther than max_dist become IGNORE."""
    flat = seg_rgb.reshape(-1, 3).astype(np.int32)
    pal = CS_PALETTE.astype(np.int32)
    d = ((flat[:, None, :] - pal[None]) ** 2).sum(-1)
    idx = d.argmin(1).astype(np.uint8)
    idx[np.sqrt(d.min(1)) > max_dist] = IGNORE
    return idx.reshape(seg_rgb.shape[:2])


def render_cityscapes(label: np.ndarray) -> np.ndarray:
    out = np.zeros(label.shape + (3,), np.uint8)
    valid = label != IGNORE
    out[valid] = CS_PALETTE[label[valid]]
    return out


def render_ade(label: np.ndarray, inter: np.ndarray | None = None,
               inter_ade: dict | None = None) -> np.ndarray:
    """Conditioning map in ADE20K colours (what ControlNet-Seg understands)."""
    inter_ade = inter_ade or DEFAULT_INTERVENTION_ADE
    lut = np.array([ADE[n] for n in CS_TO_ADE], np.uint8)
    out = np.zeros(label.shape + (3,), np.uint8)
    valid = label != IGNORE
    out[valid] = lut[label[valid]]
    if inter is not None:
        for k, name in inter_ade.items():
            out[inter == k] = ADE[name]
    return out


def render_naive_v1(label: np.ndarray, inter: np.ndarray) -> np.ndarray:
    """Reproduces the conditioning of the first manuscript version: Cityscapes
    colours, cycle lanes painted with the 'bicycle' colour and zebra stripes
    with the 'traffic sign' colour (used only as a baseline)."""
    out = render_cityscapes(label)
    out[inter == 3] = CS_PALETTE[BIKE]
    out[inter == 5] = CS_PALETTE[TSIGN]
    return out


# ----------------------------------------------------------------------------
# Scene geometry helpers
# ----------------------------------------------------------------------------
def horizon_row(label: np.ndarray) -> int:
    rows = np.where((label == ROAD).any(1))[0]
    if len(rows) == 0:
        return label.shape[0] // 2
    return int(np.percentile(rows, 2))


def depth_scale(h: int, y_h: int) -> np.ndarray:
    """Per-row perspective scale in [0,1]: 0 at the horizon, 1 at the bottom."""
    y = np.arange(h, dtype=np.float32)
    return np.clip((y - y_h) / max(h - 1 - y_h, 1), 0.0, 1.0)


def road_centre_x(label: np.ndarray) -> np.ndarray:
    """x-centre of the road for every row (nan if no road)."""
    h, w = label.shape
    xs = np.arange(w)
    road = label == ROAD
    cnt = road.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (road * xs[None]).sum(1) / cnt
    c[cnt == 0] = np.nan
    return c


def _kerb_points(label, inter, side, y_h, min_s=0.15):
    """Sidewalk pixels touching the carriageway (road/cycle lane) on one side."""
    h, w = label.shape
    carriage = ((label == ROAD) | (inter == 3)).astype(np.uint8)
    near = cv2.dilate(carriage, np.ones((3, 3), np.uint8)) > 0
    kerb = (label == SIDEWALK) & near
    cx = road_centre_x(label)
    s = depth_scale(h, y_h)
    ys, xs = np.where(kerb)
    keep = s[ys] >= min_s
    ys, xs = ys[keep], xs[keep]
    c = cx[ys]
    ok = ~np.isnan(c)
    ys, xs, c = ys[ok], xs[ok], c[ok]
    sel = xs < c if side == "left" else xs > c
    return ys[sel], xs[sel]


def _paint(label, inter, mask, cls, k, protect=DYNAMIC):
    """Write class/intervention into mask, never over dynamic objects."""
    m = mask & ~np.isin(label, protect)
    label[m] = cls
    inter[m] = k
    return int(m.sum())


# ----------------------------------------------------------------------------
# Procedural interventions  (each returns number of pixels changed)
# ----------------------------------------------------------------------------
def widen_sidewalk(label, inter, y_h, max_px=24, min_road_keep=0.55):
    """Push the kerb into the road by a perspective-scaled width; the width
    is reduced until every row keeps >= min_road_keep of its road."""
    h, w = label.shape
    s = depth_scale(h, y_h)
    road = label == ROAD
    side = (label == SIDEWALK).astype(np.uint8)
    dist = cv2.distanceTransform(1 - side, cv2.DIST_L2, 5)
    road_before = road.sum(1).astype(np.float32)
    for f in (1.0, 0.75, 0.5, 0.25):
        cand = road & (dist <= (f * max_px * s)[:, None]) & (dist > 0)
        remain = (road & ~cand).sum(1)
        rows = road_before >= 20
        if np.all(remain[rows] >= min_road_keep * road_before[rows]):
            return _paint(label, inter, cand, SIDEWALK, 1)
    return 0


def add_cycle_lane(label, inter, y_h, side="auto", max_px=18, min_road_keep=0.5):
    """Lane strip along the kerb; stays class 'road' but is tracked as
    intervention 3 (Cityscapes/ADE20K have no cycle-lane class)."""
    h, w = label.shape
    s = depth_scale(h, y_h)
    cx = road_centre_x(label)
    if side == "auto":
        nl = len(_kerb_points(label, inter, "left", y_h)[0])
        nr = len(_kerb_points(label, inter, "right", y_h)[0])
        side = "left" if nl >= nr else "right"
    sidewalk = (label == SIDEWALK).astype(np.uint8)
    dist = cv2.distanceTransform(1 - sidewalk, cv2.DIST_L2, 5)
    xs = np.arange(w)[None]
    half = (xs < cx[:, None]) if side == "left" else (xs > cx[:, None])
    half &= ~np.isnan(cx)[:, None]
    road = (label == ROAD) & (inter == 0)
    cand = road & half & (dist > 0) & (dist <= (max_px * s)[:, None]) & (s >= 0.1)[:, None]
    road_before = (label == ROAD).sum(1)
    remain = ((label == ROAD) & ~cand).sum(1)
    rows = road_before >= 20
    if not np.all(remain[rows] >= min_road_keep * road_before[rows]):
        return 0, side
    m = cand & ~np.isin(label, DYNAMIC)
    inter[m] = 3
    return int(m.sum()), side


def add_street_trees(label, inter, y_h, side, n=5, r_max=34, rng=None):
    """Tree canopies anchored at regular depth intervals along the kerb."""
    rng = rng or np.random.default_rng(0)
    h, w = label.shape
    s = depth_scale(h, y_h)
    ys, xs = _kerb_points(label, inter, side, y_h, min_s=0.2)
    if len(ys) == 0:
        return 0
    targets = np.linspace(0.25, 0.95, n) * (h - 1 - y_h) + y_h
    changed = 0
    for ty in targets:
        i = int(np.argmin(np.abs(ys - ty) + 0.01 * rng.random(len(ys))))
        y, x = int(ys[i]), int(xs[i])
        r = max(4, int(r_max * s[y]))
        m = np.zeros((h, w), np.uint8)
        trunk_top = y - int(2.0 * r)
        cv2.line(m, (x, y), (x, trunk_top), 1, max(2, int(0.22 * r)))  # trunk
        # irregular crown: several overlapping ellipses (a single disc is
        # rendered as a round sign / globe lamp by the diffusion model)
        cy = trunk_top - int(0.9 * r)
        for _ in range(6):
            dx = int(rng.normal(0, 0.45 * r)); dy = int(rng.normal(0, 0.35 * r))
            ax = int(r * rng.uniform(0.7, 1.15)); ay = int(r * rng.uniform(0.6, 1.0))
            cv2.ellipse(m, (x + dx, cy + dy), (ax, ay), int(rng.uniform(0, 180)), 0, 360, 1, -1)
        allowed = np.isin(label, [SIDEWALK, BUILDING, WALL, FENCE, SKY, VEG, TERRAIN, POLE])
        changed += _paint(label, inter, (m > 0) & allowed, VEG, 2)
    return changed


def add_street_lamps(label, inter, y_h, side, n=4, h_max=150):
    h, w = label.shape
    s = depth_scale(h, y_h)
    ys, xs = _kerb_points(label, inter, side, y_h, min_s=0.2)
    if len(ys) == 0:
        return 0
    cx = road_centre_x(label)
    targets = np.linspace(0.32, 0.9, n) * (h - 1 - y_h) + y_h
    changed = 0
    for ty in targets:
        i = int(np.argmin(np.abs(ys - ty)))
        y, x = int(ys[i]), int(xs[i])
        ph = max(6, int(h_max * s[y]))
        th = max(2, int(6 * s[y]))
        top = max(0, y - ph)
        arm = int(0.22 * ph) * (1 if (np.isnan(cx[y]) or x < cx[y]) else -1)
        m = np.zeros((h, w), np.uint8)
        cv2.line(m, (x, y), (x, top), 1, th)
        cv2.line(m, (x, top), (x + arm, top), 1, th)
        cv2.ellipse(m, (x + arm, top + th), (max(2, 2 * th), max(1, th)), 0, 0, 360, 1, -1)  # lamp head
        allowed = ~np.isin(label, [ROAD])
        changed += _paint(label, inter, (m > 0) & allowed, POLE, 4)
    return changed


def add_zebra_crossing(label, inter, y_h, n_stripes=7, depth=(0.45, 0.62),
                       min_road_frac=0.3):
    """Stripes run parallel to the driving direction (they look like bars
    across the carriageway and converge with perspective)."""
    h, w = label.shape
    y0 = int(y_h + depth[0] * (h - 1 - y_h))
    y1 = int(y_h + depth[1] * (h - 1 - y_h))
    road = (label == ROAD)
    changed = 0
    for y in range(y0, y1 + 1):
        cols = np.where(road[y])[0]
        if len(cols) < min_road_frac * w:
            continue
        xl, xr = cols.min(), cols.max()
        edges = np.linspace(xl, xr, 2 * n_stripes + 2)
        for k in range(1, 2 * n_stripes + 1, 2):
            a, b = int(edges[k]), int(edges[k + 1])
            seg = np.zeros(w, bool)
            seg[a:b] = True
            m = seg & road[y] & (inter[y] != 3)
            label[y, m] = ROAD
            inter[y, m] = 5
            changed += int(m.sum())
    return changed


# ----------------------------------------------------------------------------
# Full redesign
# ----------------------------------------------------------------------------
DEFAULT_CFG = dict(sidewalk=True, cycle_lane=True, trees=True, lamps=True,
                   zebra=True, sidewalk_px=24, lane_px=18, n_trees=5,
                   n_lamps=4, tree_r=46, lamp_h=150, n_stripes=7)


def redesign(label: np.ndarray, cfg: dict | None = None, seed: int = 0):
    """Apply the rule set. Returns (label_after, intervention_layer, log)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    rng = np.random.default_rng(seed)
    h, w = label.shape
    sc = h / 384.0  # parameters are defined for a 384-px-high image
    lab = label.copy()
    inter = np.zeros_like(lab, dtype=np.uint8)
    y_h = horizon_row(lab)
    log = {"horizon": y_h}
    if cfg["sidewalk"]:
        log["sidewalk_px"] = widen_sidewalk(lab, inter, y_h, max_px=cfg["sidewalk_px"] * sc)
    lane_side = "left" if rng.random() < 0.5 else "right"
    if cfg["cycle_lane"]:
        log["cycle_lane_px"], lane_side = add_cycle_lane(lab, inter, y_h, "auto", max_px=cfg["lane_px"] * sc)
    other = "right" if lane_side == "left" else "left"
    if cfg["trees"]:
        log["tree_px"] = add_street_trees(lab, inter, y_h, lane_side, cfg["n_trees"], cfg["tree_r"] * sc, rng)
        log["tree_px"] += add_street_trees(lab, inter, y_h, other, cfg["n_trees"], cfg["tree_r"] * sc, rng)
    if cfg["lamps"]:
        log["lamp_px"] = add_street_lamps(lab, inter, y_h, other, cfg["n_lamps"], cfg["lamp_h"] * sc)
    if cfg["zebra"]:
        log["zebra_px"] = add_zebra_crossing(lab, inter, y_h, cfg["n_stripes"])
    return lab, inter, log


def edit_mask(label_before, label_after, inter, dilate_px=9):
    m = ((label_before != label_after) | (inter > 0)).astype(np.uint8)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        m = cv2.dilate(m, k)
    return m.astype(bool)


def label_boundaries(label, inter=None):
    ids = label.astype(np.int32) * 8 + (0 if inter is None else inter.astype(np.int32))
    b = np.zeros(label.shape, bool)
    b[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    b[1:, :] |= ids[1:, :] != ids[:-1, :]
    return b


def edge_control(photo_rgb, label_after, inter, emask, canny=(100, 200)):
    """Structural cue for the second ControlNet: Canny edges of the original
    photo outside the edited region + layout boundaries (incl. zebra stripes
    and cycle-lane lines) inside it. White edges on black, RGB."""
    gray = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(gray, *canny) > 0
    e &= ~emask
    # tree crowns get no outline: a hard contour makes them look like signs
    tree = cv2.dilate((inter == 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lb = label_boundaries(label_after, inter) & emask & ~tree
    lb = cv2.dilate(lb.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    out = ((e | lb) * 255).astype(np.uint8)
    return np.stack([out] * 3, -1)


# ----------------------------------------------------------------------------
# Evaluation helpers (numpy only)
# ----------------------------------------------------------------------------
def confusion(pred, target, n=N_CLASSES):
    v = target != IGNORE
    return np.bincount(n * target[v].astype(np.int64) + pred[v], minlength=n * n).reshape(n, n)


def miou_from_confusion(cm):
    inter = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = inter / union
    return np.nanmean(iou), iou


def intervention_fidelity(pred, inter):
    """Share of each intervention's pixels predicted as the expected class."""
    out = {}
    for k, cls in INTERVENTION_EXPECTED.items():
        m = inter == k
        out[k] = float((pred[m] == cls).mean()) if m.any() else np.nan
    return out


def boundary_f1(gen_rgb, target_boundary, tol=2, canny=(100, 200)):
    gray = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2GRAY)
    pe = cv2.Canny(gray, *canny) > 0
    if pe.sum() == 0 or target_boundary.sum() == 0:
        return 0.0, 0.0, 0.0
    dt_t = cv2.distanceTransform((~target_boundary).astype(np.uint8), cv2.DIST_L2, 3)
    dt_p = cv2.distanceTransform((~pe).astype(np.uint8), cv2.DIST_L2, 3)
    prec = float((dt_t[pe] <= tol).mean())
    rec = float((dt_p[target_boundary] <= tol).mean())
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return f1, prec, rec


def intervention_boundary_recall(gen_rgb, inter, tol=2, canny=(100, 200)):
    """For each intervention: share of its outline that reappears as an
    image edge within `tol` px (do the stripes / lane lines get drawn?)."""
    gray = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2GRAY)
    pe = cv2.Canny(gray, *canny) > 0
    dt_p = cv2.distanceTransform((~pe).astype(np.uint8), cv2.DIST_L2, 3)
    out = {}
    for k in INTERVENTIONS:
        m = (inter == k).astype(np.uint8)
        if m.sum() == 0:
            out[k] = np.nan
            continue
        b = (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
        out[k] = float((dt_p[b] <= tol).mean())
    return out


def zebra_contrast(gen_rgb, inter):
    """Mean luminance of stripe pixels minus the road gaps between them
    (positive = visible light stripes)."""
    m = inter == 5
    if not m.any():
        return np.nan
    ys, xs = np.where(m)
    box = np.zeros_like(m)
    box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    gap = box & ~m
    L = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(L[m].mean() - L[gap].mean()) if gap.any() else np.nan