import sys, os, json, pycolmap
work, photos = sys.argv[1], sys.argv[2]
dense_dir = os.path.join(work, "dense")
pycolmap.undistort_images(dense_dir, os.path.join(work, "sparse_best"), photos)
pm = pycolmap.PatchMatchOptions(); pm.max_image_size = 500; pm.geom_consistency = True
pycolmap.patch_match_stereo(dense_dir, options=pm)
fo = pycolmap.StereoFusionOptions(); fo.max_image_size = 500
pycolmap.stereo_fusion(os.path.join(work, "points_dense.ply"), dense_dir, options=fo)
with open(os.path.join(work, "points_dense.ply"), "rb") as f:
    head = f.read(2048).decode("latin1")
n = int([l for l in head.splitlines() if l.startswith("element vertex")][0].split()[-1])
print("dense points", n)
stats = json.load(open(os.path.join(work, "stats.json")))
stats["points3d_dense"] = n
json.dump(stats, open(os.path.join(work, "stats.json"), "w"), indent=1)
