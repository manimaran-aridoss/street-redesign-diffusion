"""Builds street_redesign_SWEEP.ipynb: sensitivity of the edge-cue strength (lambda_edge).
Reuses the final run's conditions (final_500/cond) and, where present, its images for
lambda = 0 (seg-only) and 0.6 (dual / local). Runs alongside or after the main run."""
import json, nbformat as nbf

src = json.load(open("notebooks/01_main_experiment_500.ipynb"))
S = lambda i: "".join(src["cells"][i]["source"])

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Street redesign — sensitivity study of the edge-cue strength $\lambda_\text{edge}$

100 Cityscapes validation images (every 5th image, all three cities), proposed method in **global** and
**scene-preserving** mode with $\lambda_\text{edge} \in \{0, 0.3, 0.6, 0.9\}$ ($\lambda_\text{seg}=1.0$).
Images for $\lambda=0$ and $0.6$ are copied from the main run (`final_500`) when they exist, so only the
new settings are generated (about 1.5–2 h on a T4).

**Run all.** Click the Google Drive permission when asked. At the end, `results_sweep_100.zip` is written to
`MyDrive/street_redesign/` — upload it to the chat.
""")

cfg = S(2).replace('RUN_NAME  = "final_500"    # the 50-image test is kept in run_v2', 'RUN_NAME  = "sweep_100"')
cfg += r'''

MAIN_RUN = "final_500"                    # conditions and reusable images come from here
LAMBDAS  = [0.0, 0.3, 0.6, 0.9]
SWEEP_EVERY = 5                           # every 5th of the 500 images -> 100 images
'''
md("## 1. Configuration"); code(cfg)
md("## 2. Install packages and mount Google Drive"); code(S(4))
md("## 3. Core module"); code(S(6)); code(S(7))
md("## 4. Data (already in Drive from the main run)"); code(S(9))

code(r'''
COND = f"/content/drive/MyDrive/street_redesign/{MAIN_RUN}/cond"
MAIN = f"/content/drive/MyDrive/street_redesign/{MAIN_RUN}"
assert os.path.isdir(COND), "run the main notebook's section 5 first"
def L(iid, kind, mode="RGB"):
    return Image.open(f"{COND}/{iid}_{kind}.png").convert(mode) if mode else Image.open(f"{COND}/{iid}_{kind}.png")
ALL_IDS = IDS                               # 500 ids, same order as the main run (seed = SEED_BASE + index)
SEL = list(range(0, len(ALL_IDS), SWEEP_EVERY))
IDS = [ALL_IDS[i] for i in SEL]
SEED_OF = {ALL_IDS[i]: SEED_BASE + i for i in SEL}
missing = [i for i in IDS if not os.path.exists(f"{COND}/{i}_edge.png")]
print(len(IDS), "images;", "cities:", sorted({i.split('_')[0] for i in IDS}), "; missing conditions:", len(missing))
''')

md("## 5. Load models")
code(r'''
import torch, gc, shutil
from diffusers import (StableDiffusionControlNetPipeline, StableDiffusionControlNetInpaintPipeline,
                       ControlNetModel, UniPCMultistepScheduler)
dt = torch.float16
seg_cn  = ControlNetModel.from_pretrained(SEG_CN_ID, torch_dtype=dt)
edge_cn = ControlNetModel.from_pretrained(EDGE_CN_ID, torch_dtype=dt)
pipe_dual = StableDiffusionControlNetPipeline.from_pretrained(
    BASE_ID, controlnet=[seg_cn, edge_cn], torch_dtype=dt, safety_checker=None)
pipe_dual.scheduler = UniPCMultistepScheduler.from_config(pipe_dual.scheduler.config)
pipe_dual.to("cuda"); pipe_dual.set_progress_bar_config(disable=True)
common = dict(prompt=PROMPT, negative_prompt=NEG_PROMPT, num_inference_steps=STEPS,
              guidance_scale=GUIDANCE, height=H, width=W)
print("models ready")
''')

md("## 6. Generation (resumable; reuses main-run images for λ = 0 and 0.6)")
code(r'''
def cfg_name(mode, lam): return f"{mode}_l{int(round(lam * 10)):02d}"
def gen_path(c, iid): return f"{OUT}/gen/{c}/{iid}.png"
REUSE = {("global", 0.0): "seg_ade", ("global", 0.6): "dual", ("local", 0.6): "local"}
TIMES = json.load(open(f"{OUT}/times.json")) if os.path.exists(f"{OUT}/times.json") else {}

def run_cfg(mode, lam, fn):
    c = cfg_name(mode, lam); os.makedirs(f"{OUT}/gen/{c}", exist_ok=True); TIMES.setdefault(c, {})
    src = REUSE.get((mode, lam)); n_new = n_copy = 0
    for iid in IDS:
        dst = gen_path(c, iid)
        if os.path.exists(dst): continue
        if src and os.path.exists(f"{MAIN}/gen/{src}/{iid}.png"):
            shutil.copy(f"{MAIN}/gen/{src}/{iid}.png", dst); n_copy += 1; continue
        g = torch.Generator("cuda").manual_seed(SEED_OF[iid])
        torch.cuda.synchronize(); t = time.time()
        img = fn(iid, g, lam)
        torch.cuda.synchronize(); TIMES[c][iid] = time.time() - t
        img.save(dst); n_new += 1
        if n_new % 20 == 1:
            json.dump(TIMES, open(f"{OUT}/times.json", "w")); print(f"  {c}: {n_new} generated")
    json.dump(TIMES, open(f"{OUT}/times.json", "w"))
    print(f"{c}: {n_new} generated, {n_copy} copied from {MAIN_RUN}")

def global_fn(iid, g, lam):
    return pipe_dual(image=[L(iid, "ade"), L(iid, "edge")], controlnet_conditioning_scale=[SEG_SCALE, lam],
                     generator=g, **common).images[0]
for lam in LAMBDAS:
    run_cfg("global", lam, global_fn)
''')

code(r'''
del pipe_dual; gc.collect(); torch.cuda.empty_cache()
pipe_inp = StableDiffusionControlNetInpaintPipeline.from_pretrained(
    INPAINT_ID, controlnet=[seg_cn, edge_cn], torch_dtype=dt, safety_checker=None)
pipe_inp.scheduler = UniPCMultistepScheduler.from_config(pipe_inp.scheduler.config)
pipe_inp.to("cuda"); pipe_inp.set_progress_bar_config(disable=True)

def local_fn(iid, g, lam):
    photo = L(iid, "photo"); mask = L(iid, "mask", "L")
    out = pipe_inp(image=photo, mask_image=mask, control_image=[L(iid, "ade"), L(iid, "edge")],
                   controlnet_conditioning_scale=[SEG_SCALE, lam], strength=1.0,
                   generator=g, **common).images[0].resize((W, H))
    a = cv2.GaussianBlur(np.array(mask, np.float32) / 255.0, (0, 0), 3)[..., None]
    comp = np.array(out, np.float32) * a + np.array(photo, np.float32) * (1 - a)
    return Image.fromarray(comp.clip(0, 255).astype(np.uint8))
for lam in LAMBDAS:
    run_cfg("local", lam, local_fn)
''')

md("## 7. Segmentation and metrics")
seg_cell = S(22).replace('ALL = METHODS + (["pix2pix"] if os.path.isdir(f"{OUT}/gen/pix2pix") else [])',
                         'ALL = [cfg_name(m, l) for m in ("global", "local") for l in LAMBDAS]')
code(seg_cell)
met = S(24)
# KID subsets must fit 100 images
met = met.replace("subset_size=min(200, len(IDS) // 2)", "subset_size=min(50, len(IDS) // 2)")
met = met.replace('edited = m not in ("real", "cn_orig")', 'edited = m != "real"')
met = met.replace('df.to_csv(f"{OUT}/per_image_metrics.csv", index=False)',
                  'df.to_csv(f"{OUT}/per_image_metrics.csv", index=False)')
code(met)
code(r'''
# mIoU inside the edit mask, per configuration
miou_m = {}
for m in ALL:
    cm = np.zeros((19, 19), np.int64)
    for iid in IDS:
        t = np.array(L(iid, "after", None)); t[~(np.array(L(iid, "mask", "L")) > 127)] = 255
        cm += sr.confusion(np.array(Image.open(f"{OUT}/seg/{m}/{iid}.png")), t)
    miou_m[m] = 100 * sr.miou_from_confusion(cm)[0]
json.dump(miou_m, open(f"{OUT}/miou_edited_region.json", "w"), indent=1)
print({k: round(v, 1) for k, v in miou_m.items()})
''')

md("## 8. Package results")
code(r'''
import zipfile
z = f"/content/drive/MyDrive/street_redesign/results_{RUN_NAME}.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for name in ("per_image_metrics.csv", "summary_dataset_level.json", "miou_edited_region.json", "times.json"):
        if os.path.exists(f"{OUT}/{name}"): f.write(f"{OUT}/{name}", name)
    # a few example images per configuration for a qualitative strip
    for m in ALL:
        for iid in IDS[:4]:
            f.write(gen_path(m, iid), f"examples/{m}/{iid}.jpg") if False else None
            im = Image.open(gen_path(m, iid)).convert("RGB"); p = f"/content/_tmp_{m}_{iid}.jpg"
            im.save(p, quality=88); f.write(p, f"examples/{m}/{iid}.jpg")
    for iid in IDS[:4]:
        p = f"/content/_tmp_photo_{iid}.jpg"; L(iid, "photo").save(p, quality=88); f.write(p, f"examples/photo/{iid}.jpg")
print("written", z, round(os.path.getsize(z) / 1e6, 1), "MB")
''')

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}}
nbf.write(nb, "notebooks/02_sensitivity_lambda_edge.ipynb")
print("ok", len(cells), "cells")
