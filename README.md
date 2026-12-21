# Photogrammetry demo: a cat chasing a butterfly

A Mullins-style point-cloud flythrough, built end to end from a synthetic
capture: a procedural Blender scene (cat frozen mid-leap, butterfly ahead of
its paws), rendered "photos", real SIFT + Structure-from-Motion in COLMAP,
CPU multi-view-stereo densification, and the resulting point cloud rendered
back in Blender with a moving camera. Nothing in the point cloud comes from
the original meshes — every point is triangulated / stereo-matched from the
rendered photos.

![Capture contact sheet](results/contact_sheet_f8.png)
![Point cloud still](results/pointcloud_still_f8.png)

## The aperture experiment

Same scene, same 36 camera positions, 43 mm lens (full-frame 36 mm sensor
assumed), focus on the cat. Only the f-stop changes: f/2, f/4, f/8.
Photos are 800×600 Cycles renders (6 samples + denoiser).

| capture | SIFT keypoints | per image | inlier matches | registered | sparse 3D points | reproj. error | camera-position error vs ground truth |
|---|---|---|---|---|---|---|---|
| f/2 | 65,989 | 1,833 | 40,192 | 31/36 | 4,980 | 0.69 px | **2.78 m mean — model geometrically wrong** |
| f/4 | 73,716 | 2,048 | 47,109 | 31/36 | 6,446 | 0.71 px | 0.009 m |
| f/8 | 76,166 | 2,116 | 48,759 | 31/36 | 6,515 | 0.72 px | 0.025 m |

![Sparse clouds compared](results/comparison_sparse_f2_f4_f8.png)

What this shows:

- Shallow depth of field at f/2 blurs everything except the cat. Keypoints
  drop ~13% and inlier matches ~18% vs f/8 — but the dramatic effect is
  qualitative: the f/2 reconstruction *registers* 31/36 images with a
  healthy-looking 0.69 px reprojection error, yet the recovered camera
  positions are metres from the truth. Blur + the repetitive checker patio
  produce confident wrong matches, and bundle adjustment happily fits a
  distorted model. Low reprojection error does not mean a correct model.
  (Re-running the f/2 mapper with different seeds gave camera errors of
  0.68–3.05 m — consistently bad, not a one-off.)
- f/4 and f/8 are nearly identical in counts; f/4's camera error happened
  to be smallest in this run. For photogrammetry you want deep focus:
  f/8–f/11 in the real world, trading ISO/shutter for sharpness everywhere.
- 5 of 36 images never register in any set (views from behind the wall /
  fence with too little overlap).

The flythrough video is rendered from the f/8 reconstruction, densified to
25,928 points by plane-sweep stereo (14,032 points after subject crop +
outlier filtering for the video), shot at 43 mm f/2 — shallow DOF is a
*rendering* choice there, which is exactly where it belongs.

## Pipeline / how to re-run

Tools used: Blender 4.2.9 LTS (tarball), pycolmap 4.2.1 (COLMAP SIFT +
incremental mapper, CPU), OpenCV, ffmpeg. No GPU.

```bash
# 1. Capture sets (36 photos each; ~10 s/photo on 4 CPU cores)
for f in 8 4 2; do
  blender -b --python scripts/capture.py -- $f photos/f$f 36 800 600 6
done

# 2. SfM per aperture (SIFT extraction, guided exhaustive matching, mapper)
python scripts/sfm.py photos/f8 colmap/f8     # repeat for f4, f2

# 3. Densify f/8 (COLMAP PatchMatch needs CUDA; this is a CPU plane-sweep MVS)
python scripts/mvs.py colmap/f8 photos/f8 colmap/f8/points_dense.ply

# 4. Align cloud to Blender world (Umeyama on camera centers vs ground truth;
#    ground truth is used only for placement/scale, not for the geometry)
python scripts/align_cloud.py colmap/f8 photos/f8 \
    colmap/f8/points_dense.ply colmap/f8/points_dense_aligned.ply
python scripts/filter_cloud.py colmap/f8/points_dense_aligned.ply \
    colmap/f8/points_subject.ply 2.3

# 5. Flythrough frames + video (192 frames, 24 fps, 854x480, 43 mm f/2)
blender -b --python scripts/flythrough.py -- \
    colmap/f8/points_subject.ply frames 192 854 480 4 2 \
    output/cat_butterfly_pointcloud.blend
ffmpeg -framerate 24 -i frames/frame_%04d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 20 output/cat_butterfly_flythrough.mp4
```

## Files

- `scripts/scene.py` — procedural garden + leaping tabby cat + butterfly
- `scripts/capture.py` — capture-set renderer (aperture/count/resolution args)
- `scripts/sfm.py` — COLMAP extraction/matching/mapping + stats.json
- `scripts/mvs.py` — CPU plane-sweep densification from COLMAP poses
- `scripts/align_cloud.py`, `scripts/filter_cloud.py` — alignment, cleanup
- `scripts/flythrough.py` — point-cloud scene, animated camera, frame render
- `results/` — sample photos, contact sheet, comparison stills
- `output/cat_butterfly_flythrough.mp4` — 8 s, 24 fps, 854×480
- `output/cat_butterfly_pointcloud.blend` — point cloud + animated camera
- `colmap/f*/stats.json` — measured numbers per aperture

## Knobs to explore

- Photo count / orbit radius in `capture.py` (more overlap → more registered)
- `peak_threshold` in `sfm.py` (lower = more, weaker keypoints)
- Point radius / emission strength in `flythrough.py`; camera path in
  `cam_pose()`; render aperture (try f/2 vs f/8 focus pulls)
- Remove the checker patio in `scene.py` and see if f/2 recovers —
  repetitive texture is the likely poison

## Honest limitations vs Mullins

- ~26k dense points vs his tens of millions; 36 photos vs hundreds.
  The cat reads as an orange point cluster, not a crisp silhouette —
  smooth fur-like surfaces are SIFT-poor, and 800×600 photos cap detail.
- No Nuke compositing (no laptop plate / screen transition); the video is
  a straight Blender render of the cloud on a dark background.
- Densification is a simple plane-sweep, not COLMAP PatchMatch (CUDA-only),
  so there are streak artifacts along depth planes.
- The scene is stylized-procedural; the "talent" is a capsule cat.
- Alignment to world coordinates uses ground-truth camera positions
  (similarity transform only); geometry itself is purely from the photos.

## HD upgrade: defined cat + butterfly, fly-through video

Damian asked for high definition, a *defined* cat and butterfly, and a
camera that flies **through** the scene. The lever is not millions of
photos — Mullins used hundreds of photos — it is millions of *points* and
views close enough that the subject fills the frame.

What changed:

- **Capture**: 72 photos at 1920×1440, f/8, 43 mm, in three
  front-hemisphere rings (wide garden / mid / close subject at ~2 m).
  The original full orbit put cameras behind the wall/fence; those views
  never registered. Now **70/72 register** (was 31/36).
- **SfM**: 663,686 SIFT keypoints (9,218/photo, was 2,116), 221,327 inlier
  matches over 645 capture-design pairs (exhaustive matching at this
  feature count OOM-killed / was prohibitively slow on CPU; pairs are
  ring neighbours + same-azimuth cross-ring views, chosen from the capture
  design, not ground-truth geometry). Sparse cloud **35,346 points**
  (was 6,515), mean camera-position error vs ground truth **0.0029 m**.
- **Densification**: plane-sweep MVS upgraded with patch cost (5×5),
  coarse-to-fine depth refinement, all 70 views as references:
  **1,833,599 raw dense points** (was 25,928). Raw dense is noisy — flat
  sky and smooth surfaces get false depths — so the video cloud is a
  merge of the accurate sparse cloud (24,595 pts after filtering) with
  dense points that survive sky-colour removal, voxel support ≥6 views
  and outlier filtering (44,563 pts): **69,158 points** total, in which
  the cat's ears, head, legs and curved tail and the butterfly at its
  paws are clearly readable.
- **Video**: `output/cat_butterfly_flythrough_hd.mp4` — **1920×1080,
  24 fps, 240 frames, 10 s**, 43 mm f/2. The camera starts wide in the
  garden, dollies through the scene, passes close alongside the
  butterfly and cat head, continues past, and ends looking back at the
  cat from behind. Point radius 0.0045 m, sRGB→linear colour correction.

![HD point cloud still](results/pointcloud_still_hd.png)
![HD close pass](results/pointcloud_close_hd.png)
![HD capture contact sheet](results/contact_sheet_hd.png)

Re-run:

```bash
blender -b --python scripts/capture.py -- 8 photos/f8_hd 72 1920 1440 4 "" hd
PEAK_THRESHOLD=0.004 MATCH=pairs MATCH_THREADS=2 \
  python scripts/sfm.py photos/f8_hd colmap/f8_hd
DS=2 PLANES=80 REFINE_PLANES=9 PATCH=5 GRAD_MIN=0 COST_MAX=7 MARGIN=0.7 \
  STEP=2 REF_STRIDE=1 NEIGH=6 \
  python scripts/mvs.py colmap/f8_hd photos/f8_hd colmap/f8_hd/points_dense.ply
python scripts/align_cloud.py colmap/f8_hd photos/f8_hd \
    colmap/f8_hd/points_dense.ply colmap/f8_hd/points_dense_aligned.ply
python scripts/align_cloud.py colmap/f8_hd photos/f8_hd \
    colmap/f8_hd/points_sparse.ply colmap/f8_hd/points_sparse_aligned.ply
python scripts/merge_filter.py colmap/f8_hd/points_sparse_aligned.ply \
    /tmp/sparse_video.ply 0.006 4.8 1
python scripts/merge_filter.py colmap/f8_hd/points_dense_aligned.ply \
    /tmp/dense_strict.ply 0.02 4.8 6
# concatenate the two PLYs -> colmap/f8_hd/points_video_hd.ply (69,158 pts)
blender -b --python scripts/flythrough.py -- \
    colmap/f8_hd/points_video_hd.ply frames_hd 240 1920 1080 2 2 \
    output/cat_butterfly_pointcloud_hd.blend 0.0045 1.6 through
ffmpeg -framerate 24 -i frames_hd/frame_%04d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 24 output/cat_butterfly_flythrough_hd.mp4
```

Honest limits: 1.83M raw dense points but only ~69k survive consistency
filtering at a quality where the subject reads — the CPU plane-sweep is
the bottleneck, not photo count. Mullins' tens of millions of *clean*
points come from Metashape-grade MVS on a GPU. Next lever would be a
better MVS (colour+gradient cost, geometric-consistency fusion) or
COLMAP PatchMatch on a GPU machine.

## Run it on your RTX 4090 (CUDA + micromamba)

Damian has a 4090 and uses micromamba, so there is now a GPU version:
conda-forge CUDA builds of COLMAP/pycolmap, GPU SIFT + matching, real
COLMAP PatchMatch dense stereo with geometric consistency (the stage
that was quality-limiting on CPU), Cycles GPU capture/render, and an
optional PyTorch + gsplat 3D Gaussian Splatting path for comparison
(continuous/photoreal vs the discrete-point Mullins look).

```bash
CONDA_OVERRIDE_CUDA=13.5 micromamba create -f environment.yml  # see note in environment.yml
micromamba activate photogrammetry-demo-muse
python scripts/run_cuda.py --quality ultra   # 120 photos, 2560x1920
python scripts/run_3dgs.py --quality ultra --gsplat-dir ./gsplat
```

Full guide, expected gains, and troubleshooting: [CUDA.md](CUDA.md).
New files: `environment.yml`, `scripts/run_cuda.py`,
`scripts/run_3dgs.py`; `capture.py`/`flythrough.py` gained
`BLENDER_DEVICE=gpu` support (CPU remains the default).
