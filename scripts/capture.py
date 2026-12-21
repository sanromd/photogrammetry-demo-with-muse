"""Render photogrammetry capture set. Usage:
blender -b --python capture.py -- <fstop> <outdir> <count> <w> <h> [samples] [save_blend]"""
import bpy, sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as S
from mathutils import Vector

argv = sys.argv[sys.argv.index("--")+1:]
fstop = float(argv[0]); outdir = argv[1]; count = int(argv[2])
W = int(argv[3]); H = int(argv[4])
samples = int(argv[5]) if len(argv) > 5 else 16
save_blend = argv[6] if len(argv) > 6 else ""

head, bfly = S.build()
os.makedirs(outdir, exist_ok=True)

sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.samples = samples
sc.cycles.device = 'CPU'
sc.cycles.use_denoising = True
sc.render.resolution_x = W; sc.render.resolution_y = H
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.view_settings.view_transform = 'Standard'

cam_data = bpy.data.cameras.new("CaptureCam")
cam = bpy.data.objects.new("CaptureCam", cam_data)
sc.collection.objects.link(cam); sc.camera = cam
cam_data.lens = 43.0            # mm, as requested
cam_data.sensor_width = 36.0    # full frame assumption
cam_data.sensor_height = 24.0
cam_data.dof.use_dof = True
cam_data.dof.aperture_fstop = fstop

target = Vector((0.25, 0, 0.95))       # cat/butterfly action center
focus_point = Vector((0.35, 0, 1.05))  # focus on cat
poses = []
for i in range(count):
    az = 2*math.pi*i/count + 0.35*math.sin(i*2.7)
    # two interleaved rings: near/low and far/high, plus some top-ish views
    ring = i % 3
    if ring == 0:   r, z = 3.1, 1.15 + 0.35*math.sin(i*1.3)
    elif ring == 1: r, z = 3.9, 1.9 + 0.4*math.cos(i*0.9)
    else:           r, z = 4.5, 2.7
    pos = Vector((target.x + r*math.cos(az), target.y + r*math.sin(az), z))
    cam.location = pos
    direction = target - pos
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    cam_data.dof.focus_distance = (focus_point - pos).length
    sc.render.filepath = os.path.join(outdir, f"photo_{i:03d}.png")
    bpy.ops.render.render(write_still=True)
    poses.append({"file": f"photo_{i:03d}.png", "location": list(pos),
                  "rotation_euler": list(cam.rotation_euler),
                  "focus_distance": cam_data.dof.focus_distance})
    print(f"RENDERED {i+1}/{count} f/{fstop}", flush=True)

with open(os.path.join(outdir, "poses.json"), "w") as f:
    json.dump({"focal_mm": 43, "sensor_width_mm": 36, "fstop": fstop,
               "resolution": [W, H], "poses": poses}, f, indent=1)
if save_blend:
    bpy.ops.wm.save_as_mainfile(filepath=save_blend)
print("CAPTURE DONE", outdir)
