# Run it on your RTX 4090 (CUDA + micromamba)

The published results were produced on a 4-core CPU machine. The
quality-limiting stage was densification: COLMAP's PatchMatch stereo
requires CUDA, so the CPU run used a home-made plane-sweep MVS
(1.83M raw points, only ~69k surviving consistency filtering). On a
4090 you get the real thing, plus two extra options: GPU SIFT/matching
and Cycles GPU rendering — and, with PyTorch, 3D Gaussian Splatting.

## Quickstart

```bash
# 1. Environment (COLMAP + pycolmap CUDA builds, torch CUDA, gsplat)
CONDA_OVERRIDE_CUDA=13.5 micromamba create -f environment.yml  # see note in environment.yml
micromamba activate photogrammetry-demo-muse

# 2. Blender is separate (no conda-forge package): install 4.2 LTS+
#    from blender.org and put `blender` on PATH, or pass --blender PATH.

# 3. Full PatchMatch pipeline, pushed settings
python scripts/run_cuda.py --quality ultra
#    -> output/cat_butterfly_flythrough_cuda_ultra.mp4 (1920x1080)
#    -> colmap/cuda_ultra/stats_cuda.json (counts + stage timings)

# 4. Optional: 3D Gaussian Splatting on the same capture/SfM
git clone --recursive https://github.com/nerfstudio-project/gsplat.git
pip install -r gsplat/examples/requirements.txt
python scripts/run_3dgs.py --quality ultra --gsplat-dir ./gsplat
#    -> output/cat_butterfly_flythrough_3dgs_ultra.mp4
```

`--quality hd` reproduces the published capture (72 photos, 1920×1440)
with every stage on GPU. `--quality ultra` goes to 120 photos at
2560×1920 and full-resolution PatchMatch. Useful flags:
`--photos N`, `--matching pairs` (capture-design pairs instead of
exhaustive), `--skip-capture/--skip-sfm/--skip-dense/--skip-video`
(resume), `--dry-run` (print every command, run nothing).

## Why these packages

Verified December 2026:

- **conda-forge ships CUDA builds of COLMAP and pycolmap** for linux-64
  (e.g. `colmap-4.2.1-cuda_129...`, also `cuda_134...` variants).
  `environment.yml` pins the CUDA 13.4 variant (`cuda_134`), which
  supports Ada (RTX 4090, sm_89). These builds require
  `__cuda >= 13.4`; micromamba may under-detect it from a system
  toolkit in `/usr/local/cuda`, hence `CONDA_OVERRIDE_CUDA=13.5` when
  creating the env (see the note in `environment.yml`). Only the
  NVIDIA **driver** must come from the host; conda-forge bundles the
  CUDA runtime.
- **Do not use the PyPI pycolmap wheel**: the official wheels are built
  without CUDA, so PatchMatch would fail. (Unofficial CUDA wheels
  exist, e.g. `pycolmap-cuda12`, but conda-forge keeps everything in
  one solver.)
- **PyTorch via pip, CUDA 13.x** (Damian's preference): the env's pip
  section installs `torch`/`torchvision` from the official
  `https://download.pytorch.org/whl/cu134` index. The wheel bundles its
  CUDA 13.4 runtime, matching COLMAP's conda-forge CUDA 13.4 runtime and
  the env's `cuda-toolkit=13.4`. The host driver must support CUDA
  ≥ 13.4. Verify with
  `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
  — expect a `+cu134` version, `13.4`, `True`.
- **gsplat** (pip) JIT-compiles its CUDA kernels on first import, so
  it needs `nvcc` + CUDA headers matching torch's CUDA major version
  — hence `cuda-toolkit=13.4` in the env. The PyTorch wheel alone
  does not ship a compiler.
- **Blender** has no conda-forge executable package; install it
  separately. `capture.py`/`flythrough.py` honour
  `BLENDER_DEVICE=gpu|optix|cuda` (the runner sets `gpu`, which tries
  OptiX then CUDA) and fall back to CPU with a warning.

## PatchMatch points vs 3D Gaussian Splatting

| | PatchMatch (`run_cuda.py`) | 3DGS (`run_3dgs.py`) |
|---|---|---|
| Representation | discrete coloured points | anisotropic Gaussian splats |
| Look | **true Mullins**: glowing dust, see-through structure | continuous, photorealistic |
| Butterfly | defined if dense enough | likely the most defined of all |
| Failure modes | holes on smooth/textureless fur, sky false-depths | floaters, view-dependent artefacts, less "particle" |
| Extra deps | none beyond COLMAP | torch + gsplat + CUDA toolkit |

Recommendation: run both — they share the capture and SfM stages.
For a hybrid, `run_3dgs.py --splat-scale 0.5` shrinks the splats
toward a point-like look while keeping 3DGS's completeness. The
exported splat PLY can also be viewed in Blender with a 3DGS add-on
(e.g. KIRI Engine's) or any web splat viewer.

Alternative 3DGS route if gsplat's trainer misbehaves: Nerfstudio's
`splatfacto` (also gsplat-based): `pip install nerfstudio`, then
`ns-process-data images --data photos/cuda_ultra --output-dir <proc>`
(this re-runs COLMAP itself), `ns-train splatfacto --data <proc>`,
`ns-export gaussian-splat --load-config <config.yml> --output-dir
<exports>`. Note Nerfstudio's own install guide pins older
torch/CUDA combos; expect some version friction in this env, which is
why the direct gsplat trainer is the primary path here.

## Expected gains on a 4090 — estimates, not measurements

- Capture: 120 photos at 2560×1920, 32 Cycles samples — minutes on
  OptiX vs ~10 s/photo at 800×600 on the 4-core CPU.
- GPU SIFT + exhaustive matching of 120 large photos: minutes.
- PatchMatch with geometric consistency at full resolution: the CPU
  plane-sweep took the bulk of the HD run and produced mostly noise;
  PatchMatch should take minutes and produce a **clean multi-million
  point** cloud (fusion requires ≥3-view agreement in the runner).
  This is the stage that should finally define the butterfly's wings.
- 3DGS training, 30k steps on 120 photos: order of minutes on a 4090
  (first run adds gsplat's JIT compile).
- Fly-through render at 1080p: point/splat rasterization is cheap;
  Cycles GPU makes it a non-issue either way.

Memory: the RTX 4090 **Laptop** GPU has 16 GB of VRAM (the desktop
card has 24 GB); either is enough. Measured on the Laptop GPU with
COLMAP 4.2.1 at the `ultra` setting (2560×1920, one reference view,
20 source views, synthetic images; December 2026):

| PatchMatch pass        | Peak VRAM | Host RSS | Wall time |
|------------------------|-----------|----------|-----------|
| Photometric            | 2.3 GB    | 0.9 GB   | 20 s      |
| Geometric consistency  | 2.6 GB    | 4.4 GB   | 19 s      |

PatchMatch processes one reference view at a time, so peak VRAM does
not grow with `--photos`; it scales roughly with image area × number
of source views. Single runs, so treat the numbers as ±10 %.
At 120 views that is roughly 40 min of PatchMatch (extrapolated
linearly, not measured end to end).

**Host RAM is the tighter limit on a laptop.** COLMAP's
`PatchMatchStereo.cache_size` and `StereoFusion.cache_size` are host
RAM caches in GB, not VRAM. The runner sets both to 16 GB, which suits
a 32 GB machine; lower them in `scripts/run_cuda.py` if you have less
RAM or the system starts swapping. Fusion holds image, depth and
normal maps for every view, about 0.1 GB per view at 2560×1920
(estimated from map sizes), so 120 views want about 12 GB.

If you do hit a GPU OOM (for example at higher resolution), lower
`dense_max_image_size` in `PRESETS` in `scripts/run_cuda.py`
(e.g. 2560 → 1920); depth maps at 1920 wide are already dense.
3DGS training VRAM was not measured; if it runs out, pass
`--data-factor 2` to `scripts/run_3dgs.py` (trains at half resolution).

Driver: use a driver new enough for CUDA 13.4 (check the "CUDA
Version" field in `nvidia-smi`; it must be ≥ 13.4). Developed with
driver 620.70.06 (CUDA 13.5).
No system CUDA toolkit install is needed — the env provides the
runtimes + `nvcc`.

## Troubleshooting

- **"COLMAP build does not report CUDA support"** — you have a CPU
  build. Check `colmap --version` (should mention CUDA) and
  `micromamba list colmap` (build string should contain `cuda`).
  Recreate the env from `environment.yml`; if the solver can't find
  a `cuda_134` build, check `CONDA_OVERRIDE_CUDA` (above) or relax
  the glob in the file to `*cuda*`.
- **Unknown option `--FeatureExtraction.use_gpu`** — COLMAP renamed
  GPU flags across versions (`SiftExtraction.use_gpu` in ≤3.9,
  `FeatureExtraction.use_gpu` in 4.x). The runner probes
  `colmap <cmd> -h` and only passes flags your build advertises, so
  this should not happen; if it does, your COLMAP is much older/newer
  than 4.2 — check `colmap feature_extractor -h`.
- **PatchMatch OOM / very slow** — lower `dense_max_image_size`
  (see VRAM above). Geometric consistency roughly doubles PatchMatch
  cost; it is on because it is what makes the cloud clean.
- **Blender renders on CPU anyway** — look for "Cycles device: GPU"
  in the log. If absent, check Blender's Preferences → System →
  Cycles Render Devices (OptiX/CUDA) and that the driver is loaded;
  headless Blender still needs the NVIDIA driver, but no display.
- **`torch.cuda.is_available()` is False** — wrong torch wheel or old
  driver. Reinstall from the CUDA 13 index:
  `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu134`
  and check the driver supports CUDA 13.4 (`nvidia-smi`).
- **gsplat import hangs/fails compiling** — first import JIT-compiles
  CUDA kernels (minutes). It needs `nvcc` on PATH from the env
  (`which nvcc`) and a host compiler. `run_3dgs.py` sets
  `CUDA_HOME=$CONDA_PREFIX` and adds `$CONDA_PREFIX/targets/x86_64-linux/include`
  to `CPATH` (conda-forge's CUDA headers live there; without it the C++
  wrappers fail with `cuda_runtime.h: No such file or directory`). Using
  gsplat outside that script, export both yourself. `ModuleNotFoundError:
  packaging` means the env predates `packaging` in `environment.yml`:
  `micromamba install -n photogrammetry-demo-muse packaging`.
  After a failed build, `rm -rf ~/.cache/torch_extensions/*/gsplat_cuda`.
- **Mapper produces no reconstruction** — usually matching failed
  upstream. Try `--matching pairs`, or check that capture actually
  wrote `photos/cuda_*/poses.json` (known intrinsics come from it).

## Honesty note

These CUDA scripts were written, syntax-checked and dry-run tested on
a GPU-less machine; the CUDA stages have not been executed by the
author. Command lines follow the COLMAP 4.x CLI documentation and
gsplat's documented trainer CLI / `rasterization` API, and every
command is echoed before it runs so failures are easy to reproduce by
hand. Numbers in `stats_cuda.json` will be the real ones — if you run
it, they are worth committing back to the README next to the CPU ones.
