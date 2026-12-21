"""Point-cloud flythrough render.
Usage: blender -b --python flythrough.py -- <aligned.ply> <outdir> <frames> <w> <h> <samples> <fstop> [save_blend]
Frames=1 renders a single comparison still from the start viewpoint."""
import bpy, sys, os, math, struct
from mathutils import Vector

argv = sys.argv[sys.argv.index("--")+1:]
ply_path, outdir = argv[0], argv[1]
n_frames, W, H = int(argv[2]), int(argv[3]), int(argv[4])
samples, fstop = int(argv[5]), float(argv[6])
save_blend = argv[7] if len(argv) > 7 else ""
point_radius = float(argv[8]) if len(argv) > 8 else 0.0075
emission = float(argv[9]) if len(argv) > 9 else 1.6
path_mode = argv[10] if len(argv) > 10 else "orbit"  # orbit | through
still_t = float(argv[11]) if len(argv) > 11 else 0.0  # for 1-frame stills

bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()

# --- read binary PLY (3 float32 + 3 uchar per vertex; numpy so that
# multi-million-point CUDA clouds load in seconds, not minutes) ---
import numpy as np
with open(ply_path, "rb") as f:
    header = b""
    while b"end_header" not in header:
        header += f.readline()
    n = int([l for l in header.decode("latin1").splitlines()
             if l.startswith("element vertex")][0].split()[-1])
    raw = f.read(n * 15)
dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
               ("r", "u1"), ("g", "u1"), ("b", "u1")])
data = np.frombuffer(raw, dtype=dt, count=n)
verts = np.stack([data["x"], data["y"], data["z"]], 1)
# PLY colours are sRGB; the colour attribute is linear
cols = np.empty((n, 4), dtype=np.float32)
cols[:, :3] = (np.stack([data["r"], data["g"], data["b"]], 1)
               .astype(np.float32) / 255.0) ** 2.2
cols[:, 3] = 1.0
print(f"points: {n}")

mesh = bpy.data.meshes.new("cloud")
mesh.vertices.add(n)
mesh.vertices.foreach_set("co", verts.ravel())
attr = mesh.color_attributes.new(name="Col", type='FLOAT_COLOR', domain='POINT')
attr.data.foreach_set("color", cols.ravel())
obj = bpy.data.objects.new("PointCloud", mesh)
bpy.context.scene.collection.objects.link(obj)

# Geometry Nodes: mesh vertices -> points with radius
gn = bpy.data.node_groups.new("PointsGN", 'GeometryNodeTree')
gn.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
gn.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
gin = gn.nodes.new("NodeGroupInput"); gout = gn.nodes.new("NodeGroupOutput")
mtp = gn.nodes.new("GeometryNodeMeshToPoints")
mtp.inputs["Radius"].default_value = point_radius
setmat = gn.nodes.new("GeometryNodeSetMaterial")
gn.links.new(gin.outputs[0], mtp.inputs["Mesh"])
gn.links.new(mtp.outputs["Points"], setmat.inputs["Geometry"])
gn.links.new(setmat.outputs["Geometry"], gout.inputs[0])

mat = bpy.data.materials.new("GlowPoints"); mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
emit = nt.nodes.new("ShaderNodeEmission")
emit.inputs["Strength"].default_value = emission
vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
nt.links.new(vc.outputs["Color"], emit.inputs["Color"])
nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
setmat.inputs["Material"].default_value = mat
mod = obj.modifiers.new("GN", 'NODES'); mod.node_group = gn

world = bpy.data.worlds['World']; world.use_nodes = True
bg = world.node_tree.nodes['Background']
bg.inputs[0].default_value = (0.008, 0.01, 0.03, 1); bg.inputs[1].default_value = 1.0

sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.samples = samples
# BLENDER_DEVICE=gpu|optix|cuda renders on the GPU (see capture.py); default CPU
_want = os.environ.get("BLENDER_DEVICE", "cpu").lower()
sc.cycles.device = 'CPU'
if _want != "cpu":
    _prefs = bpy.context.preferences.addons['cycles'].preferences
    for _backend in (['OPTIX', 'CUDA'] if _want in ("gpu", "optix") else ['CUDA']):
        try:
            _prefs.compute_device_type = _backend
            _prefs.get_devices()
            _enabled = [d for d in _prefs.devices if d.type == _backend]
            if _enabled:
                for d in _prefs.devices:
                    d.use = d.type == _backend
                sc.cycles.device = 'GPU'
                print(f"Cycles device: GPU ({_backend}, "
                      f"{[d.name for d in _enabled]})", flush=True)
                break
        except Exception as e:
            print(f"Cycles {_backend} unavailable: {e}", flush=True)
    if sc.cycles.device != 'GPU':
        print("WARNING: no GPU Cycles device found, falling back to CPU",
              flush=True)
sc.cycles.use_denoising = False  # points: denoiser smears them
sc.render.resolution_x = W; sc.render.resolution_y = H
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.fps = 24
sc.view_settings.view_transform = 'Standard'

cam_data = bpy.data.cameras.new("FlyCam")
cam = bpy.data.objects.new("FlyCam", cam_data)
sc.collection.objects.link(cam); sc.camera = cam
cam_data.lens = 43.0; cam_data.sensor_width = 36.0; cam_data.sensor_height = 24.0
cam_data.dof.use_dof = True; cam_data.dof.aperture_fstop = fstop

# camera paths
def cam_pose_orbit(t):
    az = math.radians(15 + 185*t)
    r = 5.0 - 2.6*math.sin(math.pi*min(t*1.15, 1.0))
    z = 2.3 - 0.9*math.sin(math.pi*t) + 0.2*t
    target = Vector((0.25 + 0.55*t, 0, 0.95 + 0.45*t))
    pos = Vector((target.x + r*math.cos(az), r*math.sin(az), z))
    return pos, target

# Fly THROUGH the scene: wide in the garden -> dolly in -> pass close
# alongside the butterfly/cat -> continue past -> look back at the subject.
# Waypoints stay in free space (above the patio points, clear of the cat).
THROUGH_POS = [(4.4, 4.8, 2.6), (2.9, 3.4, 2.1), (1.9, 2.2, 1.75),
               (2.15, 1.05, 1.62), (1.75, -0.55, 1.55), (0.55, -1.75, 1.75),
               (-1.35, -1.95, 2.05), (-2.6, -1.2, 2.3)]
THROUGH_TGT = [(0.25, 0, 0.95), (0.3, 0, 1.0), (0.55, 0, 1.15),
               (1.05, 0.02, 1.45), (0.75, 0, 1.25), (0.35, 0, 1.05),
               (0.3, 0, 1.0), (0.3, 0, 1.0)]

def catmull_rom(points, t):
    pts = [Vector(points[0])] + [Vector(p) for p in points] + [Vector(points[-1])]
    n = len(points) - 1
    u = min(max(t, 0.0), 1.0) * n
    i = min(int(u), n - 1); f = u - i
    p0, p1, p2, p3 = pts[i], pts[i+1], pts[i+2], pts[i+3]
    return 0.5*((2*p1) + (-p0+p2)*f + (2*p0-5*p1+4*p2-p3)*f*f
                + (-p0+3*p1-3*p2+p3)*f*f*f)

def cam_pose(t):
    if path_mode == "through":
        return catmull_rom(THROUGH_POS, t), catmull_rom(THROUGH_TGT, t)
    return cam_pose_orbit(t)

os.makedirs(outdir, exist_ok=True)
for fr in range(1, n_frames+1):
    t = still_t if n_frames == 1 else (fr-1)/(n_frames-1)
    # ease in/out
    te = t*t*(3-2*t)
    pos, target = cam_pose(te)
    cam.location = pos
    cam.rotation_euler = (target-pos).to_track_quat('-Z', 'Y').to_euler()
    cam_data.dof.focus_distance = (Vector((0.4,0,1.1))-pos).length
    sc.frame_set(fr)
    sc.render.filepath = os.path.join(outdir, f"frame_{fr:04d}.png")
    bpy.ops.render.render(write_still=True)
    print(f"FRAME {fr}/{n_frames}", flush=True)
if save_blend:
    # store animation as keyframes for exploration
    for fr in range(1, n_frames+1, 8):
        t = (fr-1)/max(n_frames-1,1); te = t*t*(3-2*t)
        pos, target = cam_pose(te)
        cam.location = pos
        cam.rotation_euler = (target-pos).to_track_quat('-Z', 'Y').to_euler()
        cam.keyframe_insert("location", frame=fr)
        cam.keyframe_insert("rotation_euler", frame=fr)
    sc.frame_start, sc.frame_end = 1, n_frames
    bpy.ops.wm.save_as_mainfile(filepath=save_blend)
print("FLYTHROUGH DONE")
