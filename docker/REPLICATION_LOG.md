---
venue: IROS
year: 2020
repo: r-pad__se3_distributions
url: https://github.com/r-pad/se3_distributions
commit: fc2a0d7
paper: Learning Orientation Distributions for Object Pose Estimation
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.py, docker/prepare.py, docker/evaluate.py, docker/run_demo.sh
base_image: python:3.7-bullseye
gpu_required: "yes"
data: "downloaded, no login: authors' weights and grid features (560 MB), DenseFusion checkpoint, PoseCNN RSS2018 masks, all 2949 YCB-Video key frames from the BOP copy (2.2 GB by HTTP ranges)"
demo: mean log likelihood of the true orientation on the full YCB-Video key-frame test set, DenseFusion rows of Tables I and II with the released weights
run_command: "docker build -t se3-distributions:demo . && python3 docker/fetch_data.py <data> && DATA=<data> bash docker/run_demo.sh"
result: partial
result_detail: "Preset criterion FAIL, 7 of 9 cells inside. Non-sym / sym / all: iso Bingham 2.80/-3.88/1.70 (paper 2.80/-3.81/1.72); learned comparison with GT masks 1.98/-0.27/1.61 (1.97/-0.18/1.61); learned comparison with PoseCNN masks 1.68/-5.90/0.43 (1.18/-5.54/0.08), better than printed, outside +-0.30. Informative: cosine -1.90/-2.23/-1.95 (same as paper), full Bingham 2.14/-5.79/0.83 (2.56/-4.18/1.46), worse. PoseCNN rows, with the paper's best symmetric result, not run: checkpoint link is dead"
fixes: CUDA 11.0 build of PyTorch 1.7.1 for RTX 30 GPUs; numpy include path for the pybingham build; full Debian image because the bullseye-security apt index returns 404; DenseFusion checkpoint from the Drive folder (id in download.sh is dead); original object frames recovered from BOP ground truth; test frames read by HTTP ranges instead of the 265 GB archive
image_size: 4.25 GB (2.95 GB with the CUDA 10.2 build of PyTorch)
build_minutes: 16
work_minutes: 111
date: "2026-12-26"
---

## Summary

The paper predicts a distribution over an object's orientation from the features of a pose estimator.
With the released networks and DenseFusion features, evaluated on **all** 2949 key frames of YCB-Video
(14025 object instances, 13965 with a usable PoseCNN mask), mean log likelihood of the true orientation:

| Method (DenseFusion features) | here: non-sym / sym / all | paper | inside tolerance |
| --- | --- | --- | --- |
| Isotropic Bingham regression | 2.80 / -3.88 / 1.70 | 2.80 / -3.81 / 1.72 | yes, all three |
| Learned comparison, GT masks | 1.98 / -0.27 / 1.61 | 1.97 / -0.18 / 1.61 | yes, all three |
| Learned comparison, PoseCNN masks | 1.68 / -5.90 / 0.43 | 1.18 / -5.54 / 0.08 | **no** (non-sym +0.50, all +0.35) |
| Cosine distance (informative) | -1.90 / -2.23 / -1.95 | -1.90 / -2.23 / -1.95 | - |
| Full Bingham regression (informative) | 2.14 / -5.79 / 0.83 | 2.56 / -4.18 / 1.46 | - (outside in all three) |

The headline for non-symmetric objects (isotropic Bingham on DenseFusion is best) is reproduced. The other
headline, learned comparison on PoseCNN features for symmetric objects (-0.52) and all objects (1.74), could
not be tested. Hence **partial**.

## Repository

Networks, losses and training code; two notebooks show inference. No evaluation script for the tables. It needs
four forks of the same group (quat_math, object_pose_utils, DenseFusion, bingham), pinned in the Dockerfile.

## Steps

1. **Criterion** (fixed before the image was built): all 9 cells of isotropic Bingham, learned
   comparison with estimated and with GT masks within +-0.30 (non-sym, all) and +-0.70 (sym).
2. **Data.** `ycb_data.zip` of the authors holds training videos only (40, 85, 87-91). The test frames come from
   BOP's `ycbv_test_all.zip`; the frame and object lists are the authors' `*_keyframe.txt`.
3. **Object frames.** BOP moved the models. The offset was measured on 28 training frames annotated in both
   conventions: a pure translation (2 to 29 mm) for every object, rotation 0.00 deg. So orientations are unchanged.
4. **Checks before the likelihoods.** DenseFusion without refinement, non-symmetric objects: mean angular error
   21.69 deg (paper 21.68), ADD 0.0163 m (0.0155). ADD-S AUC 90.0 (DenseFusion paper 91.2). All in the preset ranges.
5. **Evaluation** as in the notebooks, with the authors' data set class, networks, likelihood classes and
   interpolation; only the loop, clipping at 1e-6 and averaging are ours. First run stopped with "Too many open
   files" (our script kept views of shared memory); fixed by copying.
6. **Independent checks** (scripts not in this branch). Both Bingham rows were recomputed with our own normalisation
   constant (numerical integral): isotropic 2.80 / -3.88 / 1.70, full 2.14 / -5.79 / 0.83, the same. The grid file
   equals the generated grid up to the sign of the quaternions.

## Result

```
[check] non-symmetric: mean angular error 21.69 deg (paper 21.68), ADD 0.0163 m (paper 0.0155)
[check] ADD-S AUC, mean over 21 objects: 90.0 (DenseFusion paper, per-pixel: 91.2)
[check] est masks: 13965 instances, histogram integral over SO(3) 0.666 .. 1.328, sigma max 2199
[check] bingham_iso with own normalisation: 2.80 -3.88 1.70
[demo] RESULT: FAIL (outside tolerance: learned_comparison/non-sym, learned_comparison/all)
```

## How to reproduce

```
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/r-pad__se3_distributions.git
cd r-pad__se3_distributions
docker build -t se3-distributions:demo .
python3 docker/fetch_data.py <data>        # about 3 GB, no login
DATA=<data> bash docker/run_demo.sh        # NVIDIA GPU; about 70 min on a Quadro P3000, 37 minutes on an RTX 3090, 2 CPU cores
```

## Limitations / notes

- **PoseCNN rows not run.** Weights and grid features for them are released, but the PoseCNN checkpoint needed to
  compute test features (Drive id 1UNJ56Za6..., linked by r-pad/PoseCNN and yuxng/PoseCNN) returns 404. No substitute used.
- **Learned comparison with estimated masks** is 0.50 better than printed for non-symmetric objects. The cause is probably another
  checkpoint, see "Test of this branch". The paper gives two values for the "All" cell (0.08 in Table I, -0.18 in Table II).
  1.18 and -5.54 weighted with the instance counts give 0.07, so -0.18 looks like a copy of the cell below.
- **Full Bingham** is lower than the paper with the released weights; the normalisation constant is not the cause.
- **Histogram normalisation.** The code divides by the mean over the grid vertices. This is the definition of the paper (Appendix B of
  the arXiv version: cells of equal area), not an error. It is exact for a uniform distribution, and within 1 % for random values on the
  vertices. For the peaked histograms of single examples the integral (Monte Carlo) was between 0.67 and 1.33, so our own preset check
  (1 +-0.05) was too strict and failed.
- 60 of 14025 instances without usable PoseCNN mask pixels are skipped. Scoring them at the floor gives 1.63 / -5.98 / 0.37 for the learned
  comparison. The paper does not say how it treats them.
- Fixed Bingham, mixture, dropout, confusion matrix and histogram regression rows were not run: they need tuning, a
  retrained network or weights that are not released.
- `fetch_data.py` was tested end to end except that the two large Drive zips were reused and 1 in 50 frames was fetched again (files identical).
- GT masks are BOP's visible masks, not the original label images. One run, fixed seeds.
- **Licences.** This repository, DenseFusion (MIT) and bingham (BSD-3-Clause) have a licence; `quat_math` and `object_pose_utils` have no
  licence file. The image contains code only: no YCB-Video images, models or masks, and no weights. These are downloaded by the user.

## Test of this branch

2026-12-28, second computer (RTX 3090, 2 CPU cores), all downloads made again (3.9 GB on disk, 12 minutes).

- **Change:** PyTorch 1.7.1 in its CUDA 11.0 build. The CUDA 10.2 build has no code for RTX 30 GPUs. The demo now prints each criterion;
  the limits are the same. The waiting for a shared GPU was removed.
- **Full demo twice**, the second time from a fresh clone of this branch. Both runs gave the table above, to the last digit, and end with `FAIL` for
  the same two cells. It took 37 minutes on a shared computer, with about 2 GB of GPU memory.
- **Comparison for each object** with Table 2 of the arXiv supplement (PoseCNN masks). Largest difference: isotropic Bingham 0.07, cosine
  distance 0.01. So the local and global features, the grid and the interpolation agree with the authors' ones. The learned
  comparison differs by up to 1.9 and the full Bingham by up to 7.3. The supplement gives 0.57 for the full Bingham over all
  objects, Table I gives 1.46, and we get 0.83: there were probably several checkpoints.
- **Search for a setting** that explains the learned comparison with PoseCNN masks (every fourth frame; non-sym / sym / all):

| Setting | learned comparison | isotropic Bingham |
| --- | --- | --- |
| paper | 1.18 / -5.54 / 0.08 | 2.80 / -3.81 / 1.72 |
| as in the notebooks | 1.68 / -5.87 / 0.43 | 2.78 / -3.93 / 1.68 |
| only masks above 50 pixels | 1.68 / -5.88 / 0.45 | 2.78 / -3.94 / 1.69 |
| bounding box from the PoseCNN roi | 1.62 / -1.97 / 1.04 | 2.50 / -3.03 / 1.61 |
| nearest vertex instead of four | 1.19 / -6.84 / -0.13 | - |
| dropout active | 1.21 / -6.20 / -0.02 | - |

  Active dropout is close in the mean, but not for the single objects (scissors 1.00, supplement -0.29; bowl -2.15, supplement -0.46). With
  ground truth masks it gives 1.49 / -0.86 / 1.10, where the paper has 1.97 / -0.18 / 1.61. So it is not the explanation. We did these tests
  after seeing the result, and the script is not part of this branch.
- **Links:** the PoseCNN checkpoint and the file in `download.sh` of r-pad/DenseFusion still return 404.
- **pybingham:** the build error was confirmed, and `include_dirs=[numpy.get_include()]` in its `setup.py` solves it.

## Reviewer note (2026-12-26)

All four rows for both mask types, the isotropic Bingham normalisation and the 21.69 deg angular error were recomputed from the saved per-instance results with separate code: equal within 0.01.
