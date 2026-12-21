"""Statistical outlier filter + scene bounds. Usage: filter_cloud.py in.ply out.ply"""
import sys, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,'scripts')
src=open('scripts/align_cloud.py').read()
exec(src[src.index('def read_ply'):src.index('def umeyama')])
xyz,rgb=read_ply(sys.argv[1])
tree=cKDTree(xyz)
d,_=tree.query(xyz,k=9)
mean_d=d[:,1:].mean(1)
keep=(mean_d<np.percentile(mean_d,88))&(np.linalg.norm(xyz-np.array([0.25,0,0.9]),axis=1)<float(sys.argv[3]) if len(sys.argv)>3 else 4.8)&(xyz[:,2]>-0.1)&(xyz[:,2]<3.4)
print(len(xyz),'->',keep.sum())
xyz,rgb=xyz[keep],rgb[keep]
with open(sys.argv[2],'wb') as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
    dt=np.dtype([("x","f4"),("y","f4"),("z","f4"),("red","u1"),("green","u1"),("blue","u1")])
    o=np.empty(len(xyz),dtype=dt); o["x"],o["y"],o["z"]=xyz[:,0],xyz[:,1],xyz[:,2]
    o["red"],o["green"],o["blue"]=rgb[:,0],rgb[:,1],rgb[:,2]; f.write(o.tobytes())
