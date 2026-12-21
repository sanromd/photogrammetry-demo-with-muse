"""Align COLMAP point cloud to Blender world via Umeyama similarity transform
estimated from camera centers (COLMAP) vs ground-truth capture poses.
Usage: python align_cloud.py <work_dir> <photos_dir> <in.ply> <out.ply>"""
import sys, os, json
import numpy as np

work, photos, in_ply, out_ply = sys.argv[1:5]

def read_ply(path):
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.readline()
        lines = header.decode("latin1").splitlines()
        n = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        fmt = [l for l in lines if l.startswith("format")][0]
        props = [l.split()[-1] for l in lines if l.startswith("property")]
        if "binary" in fmt:
            types = {"float": "f4", "double": "f8", "uchar": "u1", "uint8": "u1",
                     "int": "i4", "uint": "u4"}
            dt = np.dtype([(p, types[l.split()[1]]) for l, p in
                           zip([l for l in lines if l.startswith("property")], props)])
            data = np.frombuffer(f.read(), dtype=dt, count=n)
            xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
            rgb = np.stack([data["red"], data["green"], data["blue"]], 1).astype(np.uint8)
        else:
            arr = np.loadtxt(f, max_rows=n)
            xyz, rgb = arr[:, :3], arr[:, 3:6].astype(np.uint8)
    return xyz, rgb

def umeyama(src, dst):
    """Similarity transform src->dst: dst ~= s R src + t"""
    ms, md = src.mean(0), dst.mean(0)
    X, Y = src - ms, dst - md
    U, S, Vt = np.linalg.svd(X.T @ Y / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = np.trace(np.diag(S) @ D) / (np.sum(X**2) / len(src))
    t = md - s * R @ ms
    return s, R, t

centers = json.load(open(os.path.join(work, "camera_centers.json")))
poses = {p["file"]: p["location"] for p in
         json.load(open(os.path.join(photos, "poses.json")))["poses"]}
names = [n for n in centers if n in poses]
src = np.array([centers[n] for n in names])
dst = np.array([poses[n] for n in names])
s, R, t = umeyama(src, dst)
cam_aligned = s * (R @ src.T).T + t
err = np.linalg.norm(cam_aligned - dst, axis=1)
print(f"cameras used={len(names)} scale={s:.4f} "
      f"cam align err mean={err.mean():.4f}m max={err.max():.4f}m")

xyz, rgb = read_ply(in_ply)
xyz_a = s * (R @ xyz.T).T + t
# clip far outliers for rendering (keep count honest in print)
keep = (np.linalg.norm(xyz_a - np.array([0.25, 0, 0.95]), axis=1) < 7.0) & (xyz_a[:, 2] > -0.3)
print(f"points {len(xyz)} -> kept {keep.sum()} after outlier clip")
xyz_a, rgb = xyz_a[keep], rgb[keep]

with open(out_ply, "wb") as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz_a)}\n"
             "property float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\n"
             "end_header\n").encode())
    dt = np.dtype([("x","f4"),("y","f4"),("z","f4"),("red","u1"),("green","u1"),("blue","u1")])
    out = np.empty(len(xyz_a), dtype=dt)
    out["x"], out["y"], out["z"] = xyz_a[:,0], xyz_a[:,1], xyz_a[:,2]
    out["red"], out["green"], out["blue"] = rgb[:,0], rgb[:,1], rgb[:,2]
    f.write(out.tobytes())
json.dump({"scale": float(s), "cam_err_mean_m": float(err.mean()),
           "cam_err_max_m": float(err.max()), "points_in": int(len(xyz)),
           "points_kept": int(len(xyz_a))},
          open(out_ply + ".json", "w"), indent=1)
print("wrote", out_ply)
