# Semantic-First Street Redesign

Code, notebooks and evaluation results for the paper:

> A. Manimaran, Ramesh Prasad Panda and Haripriya B. *Semantic-First Street Redesign: Constraint-Aware Procedural Layout Editing with Dual-Conditioned Diffusion for Scene-Preserving Urban Visualisation.* Submitted to *The Visual Computer* (Springer), 2026.

The pipeline is training-free. Procedural rules write five street interventions into the semantic layout of a street photograph:

- wider sidewalks
- street trees
- a cycle lane
- street lamps
- a zebra crossing

A frozen Stable Diffusion 1.5 model with two ControlNets (segmentation in ADE20K colours, plus Canny edges) then renders the redesign. It runs in one of two modes:

- **Global:** the whole image is regenerated.
- **Scene-preserving:** only the edited region is inpainted, and the rest of the photograph is kept.

## Repository layout

```
src/street_redesign.py          procedural editing rules, label mapping, conditions, metrics (CPU only)
src/test_street_redesign.py     unit tests for the rules and metrics
notebooks/
  01_main_experiment_500.ipynb  main study: 5 pipeline variants on all 500 Cityscapes val images
  02_sensitivity_lambda_edge.ipynb  edge-cue weight sweep (0, 0.3, 0.6, 0.9), both modes, 100 images
  03_baselines_500.ipynb        SD-1.5 inpainting, SDXL inpainting and InstructPix2Pix baselines
scripts/                        figures, extra metrics, and the builder for notebook 02
results/
  main_500/                     per-image metrics, dataset-level FID/KID/mIoU, tables, per-class IoU
  baselines_500/                the same for all 8 methods (5 variants + 3 baselines)
  sensitivity_100/              the same for the sweep
  baseline_summary.csv          means with 95% bootstrap CIs (scene-preserving vs baselines)
  baseline_tests.csv            paired Wilcoxon tests with Holm correction
  sweep_summary.csv             sweep metrics per mode and weight
```

## Reproducing the results

1. **Data.** Register at <https://www.cityscapes-dataset.com>. Notebook 01 downloads `gtFine_trainvaltest.zip` and `leftImg8bit_trainvaltest.zip` with `csDownload` and extracts the validation split only. Cityscapes images are not redistributed here because of the dataset licence.
2. **Main study.** Open `notebooks/01_main_experiment_500.ipynb` in Google Colab with a GPU (a T4 is enough) and choose *Run all*. Outputs go to `MyDrive/street_redesign/final_500/`. The run can be resumed: finished images are skipped.
3. **Sensitivity study.** Run `notebooks/02_sensitivity_lambda_edge.ipynb`. It reuses the images of step 2 where it can.
4. **Baselines.** Run `notebooks/03_baselines_500.ipynb` after step 2. It adds the three text-guided baselines and scores all 8 methods with the same metric code.

Settings used in all runs:

- 768×384 px images
- UniPC sampler, 30 steps, guidance scale 7.5
- λ_seg = 1.0, λ_edge = 0.6
- seed 1234 + image index, the same for every method
- SegFormer-B5 (Cityscapes) as the evaluation segmenter

The notebooks pin `diffusers==0.43.0`. See `requirements.txt` for the rest.

## Main numbers (Cityscapes val, 500 images)

| Method | FID ↓ | Object fidelity (%) ↑ | LPIPS (unedited) ↓ |
|---|---|---|---|
| Proposed, global | 102.9 | 45.7 | 0.608 |
| Proposed, scene-preserving | 34.7 | 41.4 | 0.002 |
| SD-1.5 inpainting (same mask, no layout) | 8.0 | 14.9 | 0.001 |
| SDXL inpainting | 21.9 | 12.0 | 0.009 |
| InstructPix2Pix | 84.2 | 18.6 | 0.363 |

Object fidelity is the mean, over sidewalk, trees and lamps, of the share of planned pixels that the segmenter assigns to the planned class. The paper has the full set of metrics and the statistical tests.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

The code is released under the MIT licence (`LICENSE`). Cityscapes data are subject to their own licence terms.
