"""Voxel-downsample + statistical outlier filter for a dense cloud.
Usage: merge_filter.py in.ply out.ply [voxel_m] [radius_m]
Keeps points within radius of the subject center, averages each voxel
(color too), then drops points whose mean kNN distance is an outlier."""
import sys, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, 'scripts')
src = open('scripts/align_cloud.py').read()
exec(src[src.index('def read_ply'):src.index('def umeyama')])

xyz, rgb = read_ply(sys.argv[1])
voxel = float(sys.argv[3]) if len(sys.argv) > 3 else 0.008
radius = float(sys.argv[4]) if len(sys.argv) > 4 else 4.8
min_count = int(sys.argv[5]) if len(sys.argv) > 5 else 1
center = np.array([0.25, 0, 0.9])
keep = (np.linalg.norm(xyz - center, axis=1) < radius) & (xyz[:, 2] > -0.1) & (xyz[:, 2] < 3.6)
xyz, rgb = xyz[keep], rgb[keep]
print(f"in {len(keep)} -> within radius {len(xyz)}")
# Drop sky-coloured points: plane sweep happily puts the flat sky at some
# depth. Sky is pale blue (high R, B >> R); the butterfly's blue is saturated
# (low R) so it survives.
r, g, b = rgb[:,0].astype(int), rgb[:,1].astype(int), rgb[:,2].astype(int)
sky = (r > 80) & (b > r + 35) & (b > g + 15)
xyz, rgb = xyz[~sky], rgb[~sky]
print(f"sky-colour filter -> {len(xyz)}")

keys = np.floor(xyz / voxel).astype(np.int64)
# pack voxel keys into one int64 (coords are within +-8 m / voxel)
off = 4096
packed = ((keys[:,0]+off) * 8192 + (keys[:,1]+off)) * 8192 + (keys[:,2]+off)
order = np.argsort(packed)
packed_s = packed[order]
uniq, starts, counts = np.unique(packed_s, return_index=True, return_counts=True)
xyz_s, rgb_s = xyz[order], rgb[order].astype(np.float64)
xyz_v = np.add.reduceat(xyz_s, starts, axis=0) / counts[:, None]
rgb_v = np.add.reduceat(rgb_s, starts, axis=0) / counts[:, None]
print(f"voxel {voxel} m -> {len(xyz_v)} points")
if min_count > 1:
    m = counts >= min_count
    xyz_v, rgb_v = xyz_v[m], rgb_v[m]
    print(f"support >= {min_count} views -> {len(xyz_v)} points")

tree = cKDTree(xyz_v)
d, _ = tree.query(xyz_v, k=9, workers=4)
mean_d = d[:, 1:].mean(1)
keep2 = mean_d < np.percentile(mean_d, 92)
xyz_v, rgb_v = xyz_v[keep2], rgb_v[keep2]
print(f"outlier filter -> {len(xyz_v)} points")

with open(sys.argv[2], 'wb') as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz_v)}\n"
             "property float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\n"
             "end_header\n").encode())
    dt = np.dtype([("x","f4"),("y","f4"),("z","f4"),("red","u1"),("green","u1"),("blue","u1")])
    o = np.empty(len(xyz_v), dtype=dt)
    o["x"], o["y"], o["z"] = xyz_v[:,0], xyz_v[:,1], xyz_v[:,2]
    o["red"], o["green"], o["blue"] = (np.clip(rgb_v,0,255).astype(np.uint8).T)
    f.write(o.tobytes())
