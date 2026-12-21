"""COLMAP SfM on a capture set. Usage: python sfm.py <photos_dir> <work_dir> [--dense]
Writes stats.json and exports points.ply in work_dir."""
import sys, os, json, shutil
import pycolmap

photos, work = sys.argv[1], sys.argv[2]
dense = "--dense" in sys.argv
os.makedirs(work, exist_ok=True)
db = os.path.join(work, "database.db")
reuse = os.environ.get("REUSE_DB") and os.path.exists(db)
if os.path.exists(db) and not reuse:
    os.remove(db)

# Known intrinsics from poses.json: 43mm on 36mm sensor -> fx = 43/36*W
meta = json.load(open(os.path.join(photos, "poses.json")))
W, H = meta["resolution"]
fx = meta["focal_mm"] / meta["sensor_width_mm"] * W
reader = pycolmap.ImageReaderOptions()
reader.camera_model = "PINHOLE"
reader.camera_params = f"{fx},{fx},{W/2},{H/2}"
extract_opts = pycolmap.FeatureExtractionOptions()
extract_opts.max_image_size = max(W, H) + 200
extract_opts.sift.peak_threshold = float(os.environ.get("PEAK_THRESHOLD", "0.003"))
extract_opts.sift.max_num_features = int(os.environ.get("MAX_FEATURES", "8192"))
if reuse:
    print("reusing existing database (features already extracted)", flush=True)
else:
    print("extracting SIFT...", flush=True)
    pycolmap.extract_features(db, photos, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extract_opts,
                              device=pycolmap.Device.cpu)

database = pycolmap.Database.open(db)
images = database.read_all_images()
n_kp = sum(len(database.read_keypoints(im.image_id)) for im in images)
print(f"images={len(images)} keypoints={n_kp}", flush=True)

match_opts = pycolmap.FeatureMatchingOptions()
match_opts.guided_matching = os.environ.get("GUIDED", "1") == "1"
# HD feature counts OOM-killed matching with default thread count (each
# matcher thread caches descriptors); cap threads.
match_opts.num_threads = int(os.environ.get("MATCH_THREADS", "2"))
if os.environ.get("MATCH") == "pairs":
    # Capture-design pair selection (no ground-truth geometry): neighbours
    # within each 24-view ring plus same-azimuth views in the other rings.
    # Exhaustive matching at HD feature counts is prohibitively slow/memory
    # hungry on CPU; these are the pairs with real overlap anyway.
    names = sorted(p["file"] for p in meta["poses"])
    n = len(names); ring = n // 3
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
    pair_file = os.path.join(work, "pairs.txt")
    with open(pair_file, "w") as f:
        for i, j in sorted(pairs):
            f.write(f"{names[i]} {names[j]}\n")
    print(f"matching {len(pairs)} capture-design pairs...", flush=True)
    pair_opts = pycolmap.ImportedPairingOptions()
    pair_opts.match_list_path = pair_file
    pycolmap.match_image_pairs(db, matching_options=match_opts,
                               pairing_options=pair_opts,
                               device=pycolmap.Device.cpu)
else:
    print("matching exhaustive...", flush=True)
    pycolmap.match_exhaustive(db, matching_options=match_opts, device=pycolmap.Device.cpu)
database = pycolmap.Database.open(db)
n_matches = database.num_inlier_matches()
n_pairs = database.num_verified_image_pairs()
print(f"verified pairs={n_pairs} inlier matches={n_matches}", flush=True)

sparse_dir = os.path.join(work, "sparse")
os.makedirs(sparse_dir, exist_ok=True)
print("incremental mapping...", flush=True)
map_opts = pycolmap.IncrementalPipelineOptions()
map_opts.ba_refine_focal_length = False
map_opts.mapper.abs_pose_min_num_inliers = 15
map_opts.mapper.abs_pose_min_inlier_ratio = 0.15
map_opts.mapper.init_min_tri_angle = 8.0
recs = pycolmap.incremental_mapping(db, photos, sparse_dir, options=map_opts)
if not recs:
    print("MAPPING FAILED: no reconstruction")
    stats = {"photos": len(images), "keypoints": int(n_kp), "inlier_matches": int(n_matches),
             "verified_pairs": int(n_pairs), "registered": 0, "points3d": 0}
    json.dump(stats, open(os.path.join(work, "stats.json"), "w"), indent=1)
    sys.exit(1)
rec = max(recs.values(), key=lambda r: r.num_points3D())
print(rec.summary())
os.makedirs(os.path.join(work,"sparse_best"),exist_ok=True); rec.write(os.path.join(work, "sparse_best"))
# export PLY (points + colors)
rec.export_PLY(os.path.join(work, "points_sparse.ply"))
stats = {
    "photos": len(images), "keypoints": int(n_kp),
    "keypoints_per_image": round(n_kp / len(images), 1),
    "verified_pairs": int(n_pairs), "inlier_matches": int(n_matches),
    "registered": rec.num_reg_images(), "points3d_sparse": rec.num_points3D(),
    "mean_reprojection_error_px": rec.compute_mean_reprojection_error(),
    "mean_track_length": rec.compute_mean_track_length(),
}
print(json.dumps(stats, indent=1))

if dense:
    print("dense: undistort...", flush=True)
    dense_dir = os.path.join(work, "dense")
    pycolmap.undistort_images(dense_dir, os.path.join(work, "sparse_best"), photos)
    print("dense: patch match stereo (CPU)...", flush=True)
    pm_opts = pycolmap.PatchMatchOptions()
    pm_opts.max_image_size = 500
    pm_opts.geom_consistency = True
    try:
        pycolmap.patch_match_stereo(dense_dir, options=pm_opts)
        print("dense: stereo fusion...", flush=True)
        fusion_opts = pycolmap.StereoFusionOptions()
        fusion_opts.max_image_size = 500
        pycolmap.stereo_fusion(os.path.join(work, "points_dense.ply"), dense_dir,
                               options=fusion_opts)
        # count points in ply header
        with open(os.path.join(work, "points_dense.ply"), "rb") as f:
            head = f.read(2048).decode("latin1")
        for line in head.splitlines():
            if line.startswith("element vertex"):
                stats["points3d_dense"] = int(line.split()[-1])
    except Exception as e:
        stats["dense_error"] = str(e)
        print("DENSE FAILED:", e)

json.dump(stats, open(os.path.join(work, "stats.json"), "w"), indent=1)
print("SFM DONE", work)

# camera centers for alignment to ground truth
centers = {}
for im in rec.images.values():
    if im.has_pose:
        centers[im.name] = list(map(float, im.projection_center()))
json.dump(centers, open(os.path.join(work, "camera_centers.json"), "w"), indent=1)
