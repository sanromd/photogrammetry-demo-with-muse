"""CPU plane-sweep multi-view stereo densification using COLMAP poses.
(COLMAP PatchMatch requires CUDA, unavailable here.)
Usage: python mvs.py <work_dir> <photos_dir> <out.ply>"""
import sys, os
import numpy as np, cv2, pycolmap

work, photos, out_ply = sys.argv[1:4]
rec = pycolmap.Reconstruction(os.path.join(work, "sparse_best"))
cam = list(rec.cameras.values())[0]
fx, fy, cx, cy = cam.params
DS = 2  # downscale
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
print("registered views", len(imgs))

pts = np.array([p.xyz for p in rec.points3D.values()])
center = np.median(pts, axis=0)
radius = np.percentile(np.linalg.norm(pts - center, axis=1), 90)
print("scene center", center, "radius90", radius)

us, vs = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
rays_cam = np.stack([(us - K[0,2]) / K[0,0], (vs - K[1,2]) / K[1,1],
                     np.ones_like(us)], -1)  # HxWx3, z=1

all_xyz, all_rgb = [], []
N_PLANES = 80
for ri, ref in enumerate(imgs):
    if ri % 2 == 1:
        continue  # every other view as reference
    dists = sorted(((np.linalg.norm(o["C"] - ref["C"]), j) for j, o in enumerate(imgs)
                    if j != ri))
    neigh = [imgs[j] for _, j in dists[:6]]
    d_center = np.linalg.norm(center - ref["C"])
    depths = 1.0 / np.linspace(1.0/max(d_center - radius*1.15, 0.2),
                               1.0/(d_center + radius*1.15), N_PLANES)
    rays_world = rays_cam @ ref["R"]  # R^T applied: (R^T v)^T = v^T R
    best_cost = np.full((H, W), 1e9, np.float32)
    best_depth = np.zeros((H, W), np.float32)
    second_cost = np.full((H, W), 1e9, np.float32)
    for d in depths:
        X = ref["C"] + d * rays_world  # HxWx3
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
            cost += np.where(valid, diff, 0); cnt += valid
        cost = np.where(cnt >= 3, cost / np.maximum(cnt, 1), 1e9)
        better = cost < best_cost
        second_cost = np.where(better, best_cost, np.minimum(second_cost, cost))
        best_depth = np.where(better, d, best_depth)
        best_cost = np.where(better, cost, best_cost)
    # accept: low cost + clear winner + not sky-flat (gradient)
    gx = cv2.Sobel(ref["gray"], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ref["gray"], cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    ok = (best_cost < 6.0) & (second_cost - best_cost > 2.0) & (grad > 10)
    ok[::1, :] &= True
    ys, xs = np.where(ok)
    sel = (xs % 2 == 0) & (ys % 2 == 0)
    xs, ys = xs[sel], ys[sel]
    X = ref["C"] + best_depth[ys, xs][:, None] * rays_world[ys, xs]
    bgr = ref["img"][ys, xs][:, ::-1]
    all_xyz.append(X); all_rgb.append(bgr)
    print(f"ref {ref['name']}: {len(xs)} pts", flush=True)

xyz = np.concatenate(all_xyz); rgb = np.concatenate(all_rgb)
print("total dense points", len(xyz))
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
import json
stats = json.load(open(os.path.join(work, "stats.json")))
stats["points3d_dense_planesweep"] = int(len(xyz))
json.dump(stats, open(os.path.join(work, "stats.json"), "w"), indent=1)
