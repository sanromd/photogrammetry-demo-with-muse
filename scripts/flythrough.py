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

bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()

# --- read binary PLY ---
with open(ply_path, "rb") as f:
    header = b""
    while b"end_header" not in header:
        header += f.readline()
    n = int([l for l in header.decode("latin1").splitlines()
             if l.startswith("element vertex")][0].split()[-1])
    raw = f.read(n * 15)  # 3 float32 + 3 uchar
verts, cols = [], []
for i in range(n):
    x, y, z = struct.unpack_from("<fff", raw, i*15)
    r, g, b = raw[i*15+12], raw[i*15+13], raw[i*15+14]
    verts.append((x, y, z)); cols.append((r/255, g/255, b/255, 1.0))
print(f"points: {n}")

mesh = bpy.data.meshes.new("cloud")
mesh.from_pydata(verts, [], [])
attr = mesh.color_attributes.new(name="Col", type='FLOAT_COLOR', domain='POINT')
for i, c in enumerate(cols):
    attr.data[i].color = c
obj = bpy.data.objects.new("PointCloud", mesh)
bpy.context.scene.collection.objects.link(obj)

# Geometry Nodes: mesh vertices -> points with radius
gn = bpy.data.node_groups.new("PointsGN", 'GeometryNodeTree')
gn.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
gn.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
gin = gn.nodes.new("NodeGroupInput"); gout = gn.nodes.new("NodeGroupOutput")
mtp = gn.nodes.new("GeometryNodeMeshToPoints")
mtp.inputs["Radius"].default_value = 0.0075
setmat = gn.nodes.new("GeometryNodeSetMaterial")
gn.links.new(gin.outputs[0], mtp.inputs["Mesh"])
gn.links.new(mtp.outputs["Points"], setmat.inputs["Geometry"])
gn.links.new(setmat.outputs["Geometry"], gout.inputs[0])

mat = bpy.data.materials.new("GlowPoints"); mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
emit = nt.nodes.new("ShaderNodeEmission")
emit.inputs["Strength"].default_value = 1.6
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
sc.cycles.device = 'CPU'; sc.cycles.use_denoising = True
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

# camera path: wide orbit -> push toward cat/butterfly -> orbit out
def cam_pose(t):
    az = math.radians(15 + 185*t)
    r = 5.0 - 2.6*math.sin(math.pi*min(t*1.15, 1.0))
    z = 2.3 - 0.9*math.sin(math.pi*t) + 0.2*t
    target = Vector((0.25 + 0.55*t, 0, 0.95 + 0.45*t))
    pos = Vector((target.x + r*math.cos(az), r*math.sin(az), z))
    return pos, target

os.makedirs(outdir, exist_ok=True)
for fr in range(1, n_frames+1):
    t = 0.0 if n_frames == 1 else (fr-1)/(n_frames-1)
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
    for fr in range(1, 193, 8):
        t = (fr-1)/191; te = t*t*(3-2*t)
        pos, target = cam_pose(te)
        cam.location = pos
        cam.rotation_euler = (target-pos).to_track_quat('-Z', 'Y').to_euler()
        cam.keyframe_insert("location", frame=fr)
        cam.keyframe_insert("rotation_euler", frame=fr)
    sc.frame_start, sc.frame_end = 1, 192
    bpy.ops.wm.save_as_mainfile(filepath=save_blend)
print("FLYTHROUGH DONE")
