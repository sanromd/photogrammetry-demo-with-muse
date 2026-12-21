#!/usr/bin/env python3
"""Optional 3D Gaussian Splatting (3DGS) path for the cat-and-butterfly demo.

PatchMatch (scripts/run_cuda.py) gives the true Mullins look: discrete
points. 3DGS gives the modern alternative: a continuous, photorealistic
scene of anisotropic Gaussians, in which the butterfly will likely be
*more* defined, at the cost of the particle aesthetic. Try both.

This script deliberately does not reimplement 3DGS training. Training is
delegated to gsplat's own example trainer (examples/simple_trainer.py in
https://github.com/nerfstudio-project/gsplat), whose CLI is:

    python simple_trainer.py default --data_dir <dataset> \
        --data_factor <n> --result_dir <out> --save_ply --disable_viewer

where <dataset> contains images/ and sparse/0/ (COLMAP model). This
script prepares that layout from a run_cuda.py output directory, runs
the trainer, then renders the same fly-through camera path as
flythrough.py by rasterizing the exported Gaussian PLY with
gsplat.rasterization, and encodes an MP4 with ffmpeg.

Prerequisites (see CUDA.md): environment.yml env (torch CUDA + gsplat +
cuda-toolkit for gsplat's JIT-compiled kernels), a completed SfM stage
(photos + COLMAP sparse model), and a clone of the gsplat repo for its
examples/ trainer:

    git clone --recursive https://github.com/nerfstudio-project/gsplat.git
    pip install -r gsplat/examples/requirements.txt   # inside the env

    python scripts/run_3dgs.py --quality ultra --gsplat-dir ~/gsplat

Honesty note: written and syntax/dry-run tested on a GPU-less machine;
the training/rendering stages have not been executed by the author.
gsplat's rasterization API used here (means/quats/scales/opacities/
colors/viewmats/Ks) is the gsplat >= 1.0 API.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Same fly-through spline as scripts/flythrough.py (Blender world frame).
THROUGH_POS = [(4.4, 4.8, 2.6), (2.9, 3.4, 2.1), (1.9, 2.2, 1.75),
               (2.15, 1.05, 1.62), (1.75, -0.55, 1.55), (0.55, -1.75, 1.75),
               (-1.35, -1.95, 2.05), (-2.6, -1.2, 2.3)]
THROUGH_TGT = [(0.25, 0, 0.95), (0.3, 0, 1.0), (0.55, 0, 1.15),
               (1.05, 0.02, 1.45), (0.75, 0, 1.25), (0.35, 0, 1.05),
               (0.3, 0, 1.0), (0.3, 0, 1.0)]


def log(msg):
    print(f"[run_3dgs] {msg}", flush=True)


def ensure_cuda_build_env():
    """Point gsplat's JIT build at the env's CUDA toolkit.

    conda-forge CUDA keeps its headers under $PREFIX/targets/<arch>/include.
    nvcc finds them, but torch.utils.cpp_extension only adds
    $CUDA_HOME/include for the host (g++) compiles, which then fail with
    "cuda_runtime.h: No such file or directory". Inherited by subprocesses.
    """
    prefix = Path(sys.prefix)
    inc = prefix / "targets" / "x86_64-linux" / "include"
    os.environ.setdefault("CUDA_HOME", str(prefix))
    if inc.is_dir() and str(inc) not in os.environ.get("CPATH", "").split(":"):
        os.environ["CPATH"] = ":".join(
            filter(None, [str(inc), os.environ.get("CPATH")]))


def run(cmd, dry_run=False):
    log(f"$ {' '.join(str(c) for c in cmd)}")
    if dry_run:
        return
    t0 = time.time()
    proc = subprocess.run([str(c) for c in cmd])
    log(f"  -> exit {proc.returncode} in {time.time() - t0:.1f}s")
    if proc.returncode != 0:
        raise SystemExit(f"Command failed (exit {proc.returncode}). "
                         "See CUDA.md troubleshooting (3DGS section).")


def prepare_dataset(photos_dir, work, dataset_dir, dry_run):
    """gsplat simple_trainer expects <data>/images + <data>/sparse/0."""
    log(f"preparing dataset at {dataset_dir}")
    if dry_run:
        return
    images = dataset_dir / "images"
    sparse0 = dataset_dir / "sparse" / "0"
    images.mkdir(parents=True, exist_ok=True)
    sparse0.mkdir(parents=True, exist_ok=True)
    for photo in sorted(photos_dir.glob("photo_*.png")):
        dst = images / photo.name
        if not dst.exists():
            try:
                dst.symlink_to(photo.resolve())
            except OSError:
                shutil.copy2(photo, dst)
    src_model = work / "sparse_best"
    if not src_model.exists():
        raise SystemExit(
            f"{src_model} not found. Run the SfM stage first:\n"
            "  python scripts/run_cuda.py --quality ultra --skip-dense "
            "--skip-video")
    for f in src_model.iterdir():
        shutil.copy2(f, sparse0 / f.name)


def train(args, dataset_dir, result_dir):
    trainer = Path(args.gsplat_dir) / "examples" / "simple_trainer.py"
    if not trainer.exists() and not args.dry_run:
        raise SystemExit(
            f"{trainer} not found. Clone gsplat first:\n"
            "  git clone --recursive "
            "https://github.com/nerfstudio-project/gsplat.git\n"
            "  pip install -r gsplat/examples/requirements.txt\n"
            "then pass --gsplat-dir <clone path>.")
    cmd = [sys.executable, trainer, args.strategy,
           "--data_dir", dataset_dir,
           "--data_factor", args.data_factor,
           "--result_dir", result_dir,
           "--max_steps", args.max_steps,
           "--save_ply", "--disable_viewer"]
    run(cmd, dry_run=args.dry_run)


def find_splat_ply(result_dir):
    plys = sorted(result_dir.rglob("*.ply"),
                  key=lambda p: p.stat().st_mtime)
    if not plys:
        raise SystemExit(f"No .ply under {result_dir}; training may not "
                         "have saved one (check --save_ply support in "
                         "your gsplat version).")
    return plys[-1]


def catmull_rom(points, t):
    import numpy as np
    pts = [np.array(points[0], float)] + [np.array(p, float) for p in points] \
        + [np.array(points[-1], float)]
    n = len(points) - 1
    u = min(max(t, 0.0), 1.0) * n
    i = min(int(u), n - 1)
    f = u - i
    p0, p1, p2, p3 = pts[i], pts[i + 1], pts[i + 2], pts[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * f
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * f * f * f)


def umeyama(src, dst):
    """Similarity transform src->dst (same estimator as align_cloud.py)."""
    import numpy as np
    ms, md = src.mean(0), dst.mean(0)
    x, y = src - ms, dst - md
    u, s, vt = np.linalg.svd(x.T @ y / len(src))
    d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    scale = np.trace(np.diag(s) @ d) / (np.sum(x ** 2) / len(src))
    t = md - scale * r @ ms
    return scale, r, t


def render(args, photos_dir, work, ply_path, frames_dir):
    """Rasterize the trained splats along the fly-through path.

    The splats live in COLMAP coordinates; the camera path is defined in
    Blender world coordinates. The Umeyama similarity between COLMAP
    camera centers and ground-truth capture poses (the same alignment
    align_cloud.py applies to point clouds) maps the path into COLMAP
    coordinates; intrinsics are the 43 mm lens at the video resolution.
    """
    if args.dry_run:
        log(f"would render {args.frames} frames from {ply_path} "
            f"to {frames_dir} at {args.width}x{args.height}")
        return
    import numpy as np
    import torch
    from PIL import Image
    if not torch.cuda.is_available():
        raise SystemExit("torch.cuda.is_available() is False: you have a "
                         "CPU torch build. See CUDA.md (torch section).")
    from gsplat import rasterization

    # --- load Gaussian PLY (standard 3DGS export format) ---
    with open(ply_path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.readline()
        lines = header.decode("latin1").splitlines()
        n = int([l for l in lines
                 if l.startswith("element vertex")][0].split()[-1])
        props = [l.split()[-1] for l in lines if l.startswith("property")]
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(n, -1)
    col = {name: data[:, i] for i, name in enumerate(props)}
    means = np.stack([col["x"], col["y"], col["z"]], 1)
    # SH DC term -> RGB; higher-order SH ignored (view-independent colour,
    # slightly flatter than the trainer's render but fine for a flythrough)
    sh_c0 = 0.28209479177387814
    colors = 0.5 + sh_c0 * np.stack(
        [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]], 1)
    opacities = 1.0 / (1.0 + np.exp(-col["opacity"]))
    scales = np.exp(np.stack(
        [col["scale_0"], col["scale_1"], col["scale_2"]], 1))
    if args.splat_scale != 1.0:  # <1: point-like hybrid Mullins look
        scales = scales * args.splat_scale
    quats = np.stack([col["rot_0"], col["rot_1"], col["rot_2"],
                      col["rot_3"]], 1)  # wxyz, as exported
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    log(f"splats: {n}")

    dev = "cuda"
    means_t = torch.tensor(means, dtype=torch.float32, device=dev)
    quats_t = torch.tensor(quats, dtype=torch.float32, device=dev)
    scales_t = torch.tensor(scales, dtype=torch.float32, device=dev)
    opac_t = torch.tensor(opacities, dtype=torch.float32, device=dev)
    colors_t = torch.tensor(np.clip(colors, 0, 1), dtype=torch.float32,
                            device=dev)

    # --- Blender-world path -> COLMAP coordinates (inverse similarity) ---
    centers = json.load(open(work / "camera_centers.json"))
    poses = {p["file"]: p["location"] for p in
             json.load(open(photos_dir / "poses.json"))["poses"]}
    names = [nm for nm in centers if nm in poses]
    scale, rot, trans = umeyama(
        np.array([centers[nm] for nm in names]),
        np.array([poses[nm] for nm in names]))

    def to_colmap(p):
        return (rot.T @ (np.asarray(p, float) - trans)) / scale

    fx = 43.0 / 36.0 * args.width  # 43 mm lens, 36 mm sensor
    k = torch.tensor([[fx, 0, args.width / 2],
                      [0, fx, args.height / 2],
                      [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    frames_dir.mkdir(parents=True, exist_ok=True)
    for fr in range(1, args.frames + 1):
        t = (fr - 1) / max(args.frames - 1, 1)
        te = t * t * (3 - 2 * t)  # ease in/out, as flythrough.py
        pos = to_colmap(catmull_rom(THROUGH_POS, te))
        tgt = to_colmap(catmull_rom(THROUGH_TGT, te))
        # COLMAP camera convention: x right, y down, z forward
        fwd = tgt - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        r_wc = np.stack([right, down, fwd], 0)  # world->camera rotation
        viewmat = np.eye(4)
        viewmat[:3, :3] = r_wc
        viewmat[:3, 3] = -r_wc @ pos
        viewmats = torch.tensor(viewmat, dtype=torch.float32,
                                device=dev)[None]
        with torch.no_grad():
            img, _alpha, _meta = rasterization(
                means_t, quats_t, scales_t, opac_t, colors_t,
                viewmats, k, args.width, args.height,
                backgrounds=torch.tensor([[0.008, 0.01, 0.03]],
                                         dtype=torch.float32, device=dev))
        frame = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(frame).save(frames_dir / f"frame_{fr:04d}.png")
        if fr % 24 == 0 or fr == args.frames:
            log(f"frame {fr}/{args.frames}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quality", choices=["hd", "ultra"], default="ultra",
                    help="which run_cuda.py output to build on")
    ap.add_argument("--gsplat-dir", default="gsplat",
                    help="path to a clone of nerfstudio-project/gsplat")
    ap.add_argument("--strategy", choices=["default", "mcmc"],
                    default="default",
                    help="simple_trainer densification strategy")
    ap.add_argument("--data-factor", type=int, default=1,
                    help="downscale photos by this factor for training "
                         "(1 = full res; 2 = faster, softer)")
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--splat-scale", type=float, default=1.0,
                    help="<1 shrinks splats toward a point-like hybrid "
                         "Mullins look (try 0.5); 1 = photoreal")
    ap.add_argument("--skip-train", action="store_true",
                    help="render from the newest PLY of a previous run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ensure_cuda_build_env()

    tag = f"cuda_{args.quality}"
    photos_dir = ROOT / "photos" / tag
    work = ROOT / "colmap" / tag
    dataset_dir = ROOT / "colmap" / f"{tag}_3dgs_dataset"
    result_dir = ROOT / "output" / f"3dgs_{args.quality}"
    frames_dir = ROOT / f"frames_3dgs_{args.quality}"
    out_video = ROOT / "output" / \
        f"cat_butterfly_flythrough_3dgs_{args.quality}.mp4"

    prepare_dataset(photos_dir, work, dataset_dir, args.dry_run)
    if not args.skip_train:
        t0 = time.time()
        train(args, dataset_dir, result_dir)
        log(f"training wall time: {time.time() - t0:.1f}s")
    ply_path = result_dir / "splat.ply" if args.dry_run \
        else find_splat_ply(result_dir)
    log(f"splat PLY: {ply_path}")
    render(args, photos_dir, work, ply_path, frames_dir)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-framerate", 24, "-i",
         frames_dir / "frame_%04d.png", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", 20, out_video],
        dry_run=args.dry_run)
    log(f"DONE {out_video}")


if __name__ == "__main__":
    main()
