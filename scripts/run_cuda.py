#!/usr/bin/env python3
"""End-to-end CUDA pipeline for the cat-and-butterfly photogrammetry demo.

Designed for a machine with an NVIDIA GPU (developed for an RTX 4090) and
the micromamba environment in ../environment.yml:

    CONDA_OVERRIDE_CUDA=13.5 micromamba create -f environment.yml
    micromamba activate photogrammetry-demo-muse
    python scripts/run_cuda.py --quality ultra

Stages: Blender capture (Cycles GPU) -> COLMAP GPU SIFT extraction +
matching -> incremental mapper -> COLMAP PatchMatch dense stereo (CUDA)
-> stereo fusion -> align to Blender world -> voxel/outlier filter ->
Blender fly-through render (Cycles GPU) -> ffmpeg MP4.

Unlike the CPU pipeline (scripts/sfm.py + scripts/mvs.py), densification
here is COLMAP's own PatchMatch MVS with geometric consistency, which is
the stage that was quality-limiting on CPU.

Honesty note: this runner was written and syntax/dry-run tested on a
GPU-less machine. The COLMAP command lines follow the COLMAP 4.x CLI
documentation, and optional flags are only passed if `colmap <cmd> -h`
advertises them (flag names changed across COLMAP versions, e.g.
SiftExtraction.use_gpu -> FeatureExtraction.use_gpu), but the CUDA stages
themselves have not been executed by the author. If a stage fails, the
exact command is printed so it can be re-run by hand.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PRESETS = {
    # Same capture as the published HD run, but every stage on GPU.
    "hd": dict(photos=72, width=1920, height=1440, samples=32,
               dense_max_image_size=1920, frames=240,
               video=(1920, 1080), point_radius=0.0035, voxel=0.004),
    # Push it: more, larger photos; full-resolution PatchMatch.
    "ultra": dict(photos=120, width=2560, height=1920, samples=32,
                  dense_max_image_size=2560, frames=240,
                  video=(1920, 1080), point_radius=0.0028, voxel=0.003),
}


def log(msg):
    print(f"[run_cuda] {msg}", flush=True)


def run(cmd, dry_run=False, env=None, check=True):
    """Run a command, echoing it first. Returns CompletedProcess or None."""
    printable = " ".join(str(c) for c in cmd)
    log(f"$ {printable}")
    if dry_run:
        return None
    t0 = time.time()
    proc = subprocess.run([str(c) for c in cmd], env=env)
    log(f"  -> exit {proc.returncode} in {time.time() - t0:.1f}s")
    if check and proc.returncode != 0:
        raise SystemExit(
            f"Command failed (exit {proc.returncode}): {printable}\n"
            "Re-run it by hand to see the full error, or check CUDA.md "
            "troubleshooting.")
    return proc


def capture_output(cmd):
    try:
        proc = subprocess.run([str(c) for c in cmd], capture_output=True,
                              text=True, timeout=60)
        return (proc.stdout or "") + (proc.stderr or "")
    except Exception as e:  # missing binary, timeout, ...
        return f"<{e}>"


_help_cache = {}


def supported_flags(colmap, command):
    """Set of --Flag.names advertised by `colmap <command> -h`.

    COLMAP renamed options across versions (SiftExtraction.* ->
    FeatureExtraction.* etc.), so optional flags are filtered through
    this instead of being hard-coded.
    """
    if command not in _help_cache:
        text = capture_output([colmap, command, "-h"])
        flags = set()
        for token in text.replace("=", " ").split():
            if token.startswith("--"):
                flags.add(token[2:].strip(","))
        _help_cache[command] = flags
    return _help_cache[command]


def opt(colmap, command, name, value):
    """[flag, value] if this COLMAP build knows the flag, else []."""
    if name in supported_flags(colmap, command):
        return [f"--{name}", str(value)]
    log(f"  note: colmap {command} has no --{name}; skipping it")
    return []


def ply_vertex_count(path):
    with open(path, "rb") as f:
        for _ in range(64):
            line = f.readline().decode("latin1").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
            if line == "end_header":
                break
    return None


def concat_plys(inputs, output):
    """Concatenate binary PLYs in this repo's fixed format
    (float32 xyz + uchar rgb = 15 bytes/vertex, as written by
    merge_filter.py / align_cloud.py)."""
    total, blobs = 0, []
    for path in inputs:
        with open(path, "rb") as f:
            header = b""
            while b"end_header" not in header:
                header += f.readline()
            n = int([l for l in header.decode("latin1").splitlines()
                     if l.startswith("element vertex")][0].split()[-1])
            blobs.append(f.read(n * 15))
            total += n
    with open(output, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {total}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\n"
                 "property uchar blue\nend_header\n").encode())
        for blob in blobs:
            f.write(blob)
    return total


def camera_centers_from_images_txt(images_txt):
    """Parse COLMAP images.txt -> {image_name: [x, y, z]} camera centers.
    Image line: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, with the
    pose being world->camera, so center = -R^T t."""
    centers = {}
    lines = [l.strip() for l in open(images_txt)
             if l.strip() and not l.startswith("#")]
    for line in lines[::2]:  # every second line is the POINTS2D line
        parts = line.split()
        if len(parts) < 10:
            continue
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        name = parts[9]
        # R from quaternion (w, x, y, z); center = -R^T t
        r = [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),
             2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz),
             2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw),
             1 - 2 * (qx * qx + qy * qy)],
        ]
        centers[name] = [-(r[0][i] * tx + r[1][i] * ty + r[2][i] * tz)
                         for i in range(3)]
    return centers


def preflight(args):
    problems = []
    smi = capture_output(["nvidia-smi", "-L"])
    if "GPU" in smi:
        log(f"GPU: {smi.strip().splitlines()[0]}")
    else:
        problems.append(
            "nvidia-smi found no GPU. Install/check the NVIDIA driver "
            "(the conda env bundles the CUDA runtime, but the driver must "
            "come from the host).")
    version = capture_output([args.colmap, "--version"]) \
        or capture_output([args.colmap, "version"])
    first = version.strip().splitlines()[0] if version.strip() else "?"
    log(f"COLMAP: {first}")
    if "cuda" not in version.lower() and not args.allow_cpu_colmap:
        problems.append(
            "This COLMAP build does not report CUDA support "
            f"(version output: {first!r}). PatchMatch stereo requires a "
            "CUDA build. Recreate the env from environment.yml (it pins "
            "the conda-forge cuda_134 build), or pass --allow-cpu-colmap "
            "to proceed anyway (dense stage will then fail).")
    for tool, hint in [(args.blender, "install Blender 4.2+ separately "
                        "(not in conda-forge) or pass --blender PATH"),
                       ("ffmpeg", "ffmpeg is in environment.yml; is the "
                        "micromamba env activated?")]:
        if shutil.which(tool) is None and not Path(tool).exists():
            problems.append(f"{tool!r} not found: {hint}.")
    if problems and not args.dry_run:
        raise SystemExit("Preflight failed:\n- " + "\n- ".join(problems))
    for p in problems:
        log(f"WARNING (dry-run, continuing): {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quality", choices=sorted(PRESETS), default="hd")
    ap.add_argument("--photos", type=int, help="override photo count")
    ap.add_argument("--blender", default="blender",
                    help="Blender executable (default: on PATH)")
    ap.add_argument("--colmap", default="colmap",
                    help="COLMAP executable (default: on PATH)")
    ap.add_argument("--matching", choices=["exhaustive", "pairs"],
                    default="exhaustive",
                    help="exhaustive is fine on GPU; pairs = capture-design "
                         "pairs only (faster, as in the CPU HD run)")
    ap.add_argument("--skip-capture", action="store_true")
    ap.add_argument("--skip-sfm", action="store_true")
    ap.add_argument("--skip-dense", action="store_true",
                    help="stop after SfM (sparse cloud only)")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--allow-cpu-colmap", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print every command, run nothing")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.quality])
    if args.photos:
        cfg["photos"] = args.photos
    tag = f"cuda_{args.quality}"
    photos_dir = ROOT / "photos" / tag
    work = ROOT / "colmap" / tag
    frames_dir = ROOT / f"frames_{tag}"
    out_video = ROOT / "output" / f"cat_butterfly_flythrough_{tag}.mp4"
    out_blend = ROOT / "output" / f"cat_butterfly_pointcloud_{tag}.blend"
    stats = {"quality": args.quality, "config": cfg, "stages_s": {}}
    blender_env = dict(os.environ, BLENDER_DEVICE="gpu")

    preflight(args)

    def stage(name, fn):
        t0 = time.time()
        result = fn()
        stats["stages_s"][name] = round(time.time() - t0, 1)
        log(f"stage {name}: {stats['stages_s'][name]}s")
        return result

    # --- 1. Capture -------------------------------------------------------
    if not args.skip_capture:
        def capture():
            run([args.blender, "-b", "--python",
                 ROOT / "scripts" / "capture.py", "--",
                 8, photos_dir, cfg["photos"], cfg["width"], cfg["height"],
                 cfg["samples"], "", "hd"],
                dry_run=args.dry_run, env=blender_env)
        stage("capture", capture)

    # --- 2. SfM: GPU SIFT + matching + mapper -----------------------------
    sparse_best = work / "sparse_best"
    if not args.skip_sfm:
        def sfm():
            work.mkdir(parents=True, exist_ok=True)
            db = work / "database.db"
            if db.exists() and not args.dry_run:
                db.unlink()
            meta_path = photos_dir / "poses.json"
            if meta_path.exists():
                meta = json.load(open(meta_path))
                w, h = meta["resolution"]
                fx = meta["focal_mm"] / meta["sensor_width_mm"] * w
                camera_params = f"{fx},{fx},{w / 2},{h / 2}"
            else:  # dry-run before any capture
                w, h = cfg["width"], cfg["height"]
                fx = 43 / 36 * w
                camera_params = f"{fx},{fx},{w / 2},{h / 2}"
            cmd = [args.colmap, "feature_extractor",
                   "--database_path", db, "--image_path", photos_dir,
                   "--ImageReader.camera_model", "PINHOLE",
                   "--ImageReader.camera_params", camera_params,
                   "--ImageReader.single_camera", 1]
            # GPU SIFT: flag renamed across versions; pass whichever exists.
            for name in ("FeatureExtraction.use_gpu",
                         "SiftExtraction.use_gpu"):
                cmd += opt(args.colmap, "feature_extractor", name, 1)
            for name, value in [
                    ("FeatureExtraction.max_image_size", max(w, h) + 200),
                    ("SiftExtraction.max_image_size", max(w, h) + 200),
                    ("SiftExtraction.max_num_features", 16384),
                    ("SiftExtraction.peak_threshold", 0.004)]:
                cmd += opt(args.colmap, "feature_extractor", name, value)
            run(cmd, dry_run=args.dry_run)

            if args.matching == "pairs":
                names = sorted(p.name for p in photos_dir.glob("photo_*.png"))
                n, ring = len(names), max(len(names) // 3, 1)
                pairs = set()
                for i in range(n):
                    for d in (1, 2, 3, 4, 6, 8):
                        j = (i // ring) * ring + (i + d) % ring
                        pairs.add(tuple(sorted((i, j))))
                    for base in (ring, 2 * ring):
                        for d in (-1, 0, 1):
                            j = (i + base + d) % n
                            if j != i:
                                pairs.add(tuple(sorted((i, j))))
                pair_file = work / "pairs.txt"
                if not args.dry_run:
                    pair_file.write_text("".join(
                        f"{names[i]} {names[j]}\n" for i, j in sorted(pairs)))
                cmd = [args.colmap, "matches_importer",
                       "--database_path", db, "--match_list_path", pair_file,
                       "--match_type", "pairs"]
            else:
                cmd = [args.colmap, "exhaustive_matcher",
                       "--database_path", db]
            for name in ("FeatureMatching.use_gpu", "SiftMatching.use_gpu"):
                cmd += opt(args.colmap, "exhaustive_matcher", name, 1)
            for name in ("FeatureMatching.guided_matching",
                         "SiftMatching.guided_matching"):
                cmd += opt(args.colmap, "exhaustive_matcher", name, 1)
            run(cmd, dry_run=args.dry_run)

            sparse_dir = work / "sparse"
            if not args.dry_run:
                sparse_dir.mkdir(parents=True, exist_ok=True)
            cmd = [args.colmap, "mapper", "--database_path", db,
                   "--image_path", photos_dir, "--output_path", sparse_dir]
            cmd += opt(args.colmap, "mapper",
                       "Mapper.ba_refine_focal_length", 0)
            cmd += opt(args.colmap, "mapper",
                       "Mapper.abs_pose_min_num_inliers", 15)
            cmd += opt(args.colmap, "mapper",
                       "Mapper.abs_pose_min_inlier_ratio", 0.15)
            cmd += opt(args.colmap, "mapper", "Mapper.init_min_tri_angle", 8)
            run(cmd, dry_run=args.dry_run)

            if args.dry_run:
                return
            # Pick the largest sub-model; export TXT for stats/centers and
            # PLY for the sparse cloud.
            models = sorted(p for p in sparse_dir.iterdir() if p.is_dir())
            if not models:
                raise SystemExit("Mapper produced no reconstruction. "
                                 "See CUDA.md troubleshooting.")
            best, best_pts = None, -1
            for model in models:
                txt_dir = work / f"txt_{model.name}"
                txt_dir.mkdir(exist_ok=True)
                run([args.colmap, "model_converter", "--input_path", model,
                     "--output_path", txt_dir, "--output_type", "TXT"])
                pts = sum(1 for l in open(txt_dir / "points3D.txt")
                          if l.strip() and not l.startswith("#"))
                if pts > best_pts:
                    best, best_pts = model, pts
            if sparse_best.exists():
                shutil.rmtree(sparse_best)
            shutil.copytree(best, sparse_best)
            # Sparse PLY from points3D.txt directly (COLMAP's PLY export
            # includes normals, which align_cloud.py does not expect).
            # Line: POINT3D_ID X Y Z R G B ERROR TRACK[]
            rows = []
            for line in open(work / f"txt_{best.name}" / "points3D.txt"):
                if line.strip() and not line.startswith("#"):
                    p = line.split()
                    rows.append((float(p[1]), float(p[2]), float(p[3]),
                                 int(p[4]), int(p[5]), int(p[6])))
            with open(work / "points_sparse.ply", "wb") as f:
                f.write((f"ply\nformat binary_little_endian 1.0\n"
                         f"element vertex {len(rows)}\n"
                         "property float x\nproperty float y\n"
                         "property float z\nproperty uchar red\n"
                         "property uchar green\nproperty uchar blue\n"
                         "end_header\n").encode())
                for x, y, z, r, g, b in rows:
                    f.write(struct.pack("<fffBBB", x, y, z, r, g, b))
            centers = camera_centers_from_images_txt(
                work / f"txt_{best.name}" / "images.txt")
            json.dump(centers, open(work / "camera_centers.json", "w"),
                      indent=1)
            stats["registered"] = len(centers)
            stats["points_sparse"] = best_pts
            log(f"registered {len(centers)} images, "
                f"{best_pts} sparse points")
        stage("sfm", sfm)

    # --- 3. Dense: undistort + PatchMatch (CUDA) + fusion ------------------
    dense_ply = work / "points_dense.ply"
    if not args.skip_dense:
        def dense():
            dense_dir = work / "dense"
            run([args.colmap, "image_undistorter",
                 "--image_path", photos_dir, "--input_path", sparse_best,
                 "--output_path", dense_dir, "--output_type", "COLMAP",
                 "--max_image_size", cfg["dense_max_image_size"]],
                dry_run=args.dry_run)
            cmd = [args.colmap, "patch_match_stereo",
                   "--workspace_path", dense_dir,
                   "--workspace_format", "COLMAP",
                   "--PatchMatchStereo.geom_consistency", "true"]
            cmd += opt(args.colmap, "patch_match_stereo",
                       "PatchMatchStereo.max_image_size",
                       cfg["dense_max_image_size"])
            # cache_size is a host-RAM cache in GB (not VRAM); 16 suits a
            # 32 GB machine. PatchMatch itself peaks at ~2.6 GB VRAM at 2560.
            cmd += opt(args.colmap, "patch_match_stereo",
                       "PatchMatchStereo.cache_size", 16)
            run(cmd, dry_run=args.dry_run)
            cmd = [args.colmap, "stereo_fusion",
                   "--workspace_path", dense_dir,
                   "--workspace_format", "COLMAP",
                   "--output_path", dense_ply]
            cmd += opt(args.colmap, "stereo_fusion",
                       "StereoFusion.max_image_size",
                       cfg["dense_max_image_size"])
            cmd += opt(args.colmap, "stereo_fusion",
                       "StereoFusion.cache_size", 16)
            # Require agreement across >=3 views: cleaner cloud, still dense.
            cmd += opt(args.colmap, "stereo_fusion",
                       "StereoFusion.min_num_pixels", 3)
            run(cmd, dry_run=args.dry_run)
            if not args.dry_run:
                stats["points_dense_raw"] = ply_vertex_count(dense_ply)
                log(f"dense fused points: {stats['points_dense_raw']}")
        stage("dense", dense)

    # --- 4. Align + filter + merge -----------------------------------------
    video_ply = work / "points_video.ply"
    if not args.skip_dense:
        def filter_merge():
            for src, dst in [("points_dense.ply", "points_dense_aligned.ply"),
                             ("points_sparse.ply",
                              "points_sparse_aligned.ply")]:
                run([sys.executable, ROOT / "scripts" / "align_cloud.py",
                     work, photos_dir, work / src, work / dst],
                    dry_run=args.dry_run)
            # Dense: fine voxel, keep well-supported points. Sparse: as in
            # the CPU HD run. merge_filter.py resolves scripts/ relative to
            # the repo root, so run it from there.
            for src, dst, voxel, min_count in [
                    ("points_dense_aligned.ply", "dense_filtered.ply",
                     cfg["voxel"], 3),
                    ("points_sparse_aligned.ply", "sparse_filtered.ply",
                     0.006, 1)]:
                cmd = [sys.executable, ROOT / "scripts" / "merge_filter.py",
                       work / src, work / dst, voxel, 4.8, min_count]
                log(f"$ {' '.join(str(c) for c in cmd)} (cwd={ROOT})")
                if not args.dry_run:
                    proc = subprocess.run([str(c) for c in cmd], cwd=ROOT)
                    if proc.returncode != 0:
                        raise SystemExit(f"merge_filter failed for {src}")
            if not args.dry_run:
                stats["points_video"] = concat_plys(
                    [work / "sparse_filtered.ply",
                     work / "dense_filtered.ply"], video_ply)
                log(f"video cloud: {stats['points_video']} points")
        stage("filter_merge", filter_merge)

    # --- 5. Fly-through video ----------------------------------------------
    if not args.skip_video and not args.skip_dense:
        def video():
            vw, vh = cfg["video"]
            run([args.blender, "-b", "--python",
                 ROOT / "scripts" / "flythrough.py", "--",
                 video_ply, frames_dir, cfg["frames"], vw, vh,
                 2, 2, out_blend, cfg["point_radius"], 1.6, "through"],
                dry_run=args.dry_run, env=blender_env)
            out_video.parent.mkdir(parents=True, exist_ok=True)
            run(["ffmpeg", "-y", "-framerate", 24, "-i",
                 frames_dir / "frame_%04d.png", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", 22, out_video],
                dry_run=args.dry_run)
        stage("video", video)

    if not args.dry_run:
        stats_path = work / "stats_cuda.json"
        work.mkdir(parents=True, exist_ok=True)
        json.dump(stats, open(stats_path, "w"), indent=1)
        log(f"stats: {stats_path}")
        log(json.dumps(stats, indent=1))
        if not args.skip_video and not args.skip_dense:
            log(f"video: {out_video}")
    log("DONE")


if __name__ == "__main__":
    main()
