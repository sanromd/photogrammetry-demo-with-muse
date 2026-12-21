"""CPU plane-sweep multi-view stereo densification using COLMAP poses.
(COLMAP PatchMatch requires CUDA, unavailable here.)

HD upgrades vs the first version:
- patch cost (box-filtered |diff|) instead of per-pixel diff, and an
  optional image-gradient gate: with GRAD_MIN=0 smooth surfaces (the cat's
  body) densify instead of only textured edges.
- coarse-to-fine depth: coarse inverse-depth sweep, then a per-pixel
  refinement sweep around the winner, so depth layers don't quantize the
  subject into shells.
- tunable via env: DS (downscale), PLANES, REF_STRIDE, NEIGH, STEP (pixel
  subsample), COST_MAX, MARGIN, PATCH, REFINE_PLANES, GRAD_MIN.
Defaults reproduce the original run.

Usage: python mvs.py <work_dir> <photos_dir> <out.ply>"""
import sys, os, json, time
import numpy as np, cv2, pycolmap

work, photos, out_ply = sys.argv[1:4]
DS = int(os.environ.get("DS", "2"))
N_PLANES = int(os.environ.get("PLANES", "80"))
REF_STRIDE = int(os.environ.get("REF_STRIDE", "2"))
N_NEIGH = int(os.environ.get("NEIGH", "6"))
STEP = int(os.environ.get("STEP", "2"))
COST_MAX = float(os.environ.get("COST_MAX", "6.0"))
MARGIN = float(os.environ.get("MARGIN", "2.0"))
PATCH = int(os.environ.get("PATCH", "1"))
REFINE_PLANES = int(os.environ.get("REFINE_PLANES", "0"))
GRAD_MIN = float(os.environ.get("GRAD_MIN", "10"))
print(f"DS={DS} PLANES={N_PLANES} REF_STRIDE={REF_STRIDE} NEIGH={N_NEIGH} "
      f"STEP={STEP} COST_MAX={COST_MAX} MARGIN={MARGIN} PATCH={PATCH} "
      f"REFINE={REFINE_PLANES} GRAD_MIN={GRAD_MIN}", flush=True)

rec = pycolmap.Reconstruction(os.path.join(work, "sparse_best"))
cam = list(rec.cameras.values())[0]
fx, fy, cx, cy = cam.params
W, H = cam.width // DS, cam.height // DS
K = np.array([[fx/DS, 0, cx/DS], [0, fy/DS, cy/DS], [0, 0, 1.0]])

imgs = []
for im in rec.images.values():
    if not im.has_pose:
        continue
    cfw = im.cam_from_world()
    R = np.array(cfw.rotation.matrix()); t = np.array(cfw.translation)
    C = -R.T @ t
    img = cv2.imread(os.path.join(photos, im.name))
    img = cv2.resize(img, (W, H))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    imgs.append(dict(name=im.name, R=R, t=t, C=C, img=img, gray=gray))
print("registered views", len(imgs), "working res", W, H, flush=True)

pts = np.array([p.xyz for p in rec.points3D.values()])
center = np.median(pts, axis=0)
radius = np.percentile(np.linalg.norm(pts - center, axis=1), 90)
print("scene center", center, "radius90", radius, flush=True)

us, vs = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
rays_cam = np.stack([(us - K[0,2]) / K[0,0], (vs - K[1,2]) / K[1,1],
                     np.ones_like(us)], -1)

def sweep(ref, neigh, rays_world, depth_list):
    best_cost = np.full((H, W), 1e9, np.float32)
    best_depth = np.zeros((H, W), np.float32)
    second_cost = np.full((H, W), 1e9, np.float32)
    for d in depth_list:
        X = ref["C"] + (d[..., None] if np.ndim(d) else d) * rays_world
        cost = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
        for nb in neigh:
            Xc = X @ nb["R"].T + nb["t"]
            z = Xc[..., 2]
            u = (K[0,0] * Xc[..., 0] / np.maximum(z, 1e-6) + K[0,2]).astype(np.float32)
            v = (K[1,1] * Xc[..., 1] / np.maximum(z, 1e-6) + K[1,2]).astype(np.float32)
            warp = cv2.remap(nb["gray"], u, v, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
            valid = (warp >= 0) & (z > 0)
            diff = np.minimum(np.abs(ref["gray"] - warp), 40.0)
            if PATCH > 1:
                diff = cv2.boxFilter(diff, -1, (PATCH, PATCH), normalize=True)
            cost += np.where(valid, diff, 0); cnt += valid
        cost = np.where(cnt >= 3, cost / np.maximum(cnt, 1), 1e9)
        better = cost < best_cost
        second_cost = np.where(better, best_cost, np.minimum(second_cost, cost))
        best_depth = np.where(better, d, best_depth)
        best_cost = np.where(better, cost, best_cost)
    return best_cost, second_cost, best_depth

all_xyz, all_rgb = [], []
chunk_dir = out_ply + ".chunks"
os.makedirs(chunk_dir, exist_ok=True)
t0 = time.time()
for ri, ref in enumerate(imgs):
    if ri % REF_STRIDE != 0:
        continue
    chunk = os.path.join(chunk_dir, ref["name"] + ".npz")
    if os.path.exists(chunk):
        z = np.load(chunk); all_xyz.append(z["xyz"]); all_rgb.append(z["rgb"])
        print(f"ref {ref['name']}: {len(z['xyz'])} pts (cached)", flush=True)
        continue
    dists = sorted(((np.linalg.norm(o["C"] - ref["C"]), j) for j, o in enumerate(imgs)
                    if j != ri))
    neigh = [imgs[j] for _, j in dists[:N_NEIGH]]
    d_center = np.linalg.norm(center - ref["C"])
    inv = np.linspace(1.0/max(d_center - radius*1.15, 0.2),
                      1.0/(d_center + radius*1.15), N_PLANES)
    depths = 1.0 / inv
    rays_world = rays_cam @ ref["R"]
    best_cost, second_cost, best_depth = sweep(ref, neigh, rays_world, depths)
    if REFINE_PLANES > 1:
        step_inv = abs(inv[1] - inv[0])
        base_inv = 1.0 / np.maximum(best_depth, 1e-6)
        offsets = np.linspace(-1.5, 1.5, REFINE_PLANES) * step_inv
        refine = [1.0 / np.maximum(base_inv + o, 1e-6) for o in offsets]
        rc, rs, rd = sweep(ref, neigh, rays_world, refine)
        take = rc <= best_cost + 0.5
        best_depth = np.where(take, rd, best_depth)
        second_cost = np.where(take, rs, second_cost)
        best_cost = np.where(take, rc, best_cost)
    ok = (best_cost < COST_MAX) & (second_cost - best_cost > MARGIN)
    if GRAD_MIN > 0:
        gx = cv2.Sobel(ref["gray"], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ref["gray"], cv2.CV_32F, 0, 1, ksize=3)
        ok &= np.hypot(gx, gy) > GRAD_MIN
    ys, xs = np.where(ok)
    sel = (xs % STEP == 0) & (ys % STEP == 0)
    xs, ys = xs[sel], ys[sel]
    X = ref["C"] + best_depth[ys, xs][:, None] * rays_world[ys, xs]
    bgr = ref["img"][ys, xs][:, ::-1]
    np.savez_compressed(chunk, xyz=X, rgb=bgr)
    all_xyz.append(X); all_rgb.append(bgr)
    print(f"ref {ref['name']}: {len(xs)} pts  ({time.time()-t0:.0f}s elapsed)",
          flush=True)

xyz = np.concatenate(all_xyz); rgb = np.concatenate(all_rgb)
print("total dense points", len(xyz), f"in {time.time()-t0:.0f}s")
with open(out_ply, "wb") as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
             "property float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\n"
             "end_header\n").encode())
    dt = np.dtype([("x","f4"),("y","f4"),("z","f4"),("red","u1"),("green","u1"),("blue","u1")])
    out = np.empty(len(xyz), dtype=dt)
    out["x"], out["y"], out["z"] = xyz[:,0], xyz[:,1], xyz[:,2]
    out["red"], out["green"], out["blue"] = rgb[:,0], rgb[:,1], rgb[:,2]
    f.write(out.tobytes())
stats_path = os.path.join(work, "stats.json")
stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
stats["points3d_dense_planesweep"] = int(len(xyz))
json.dump(stats, open(stats_path, "w"), indent=1)
