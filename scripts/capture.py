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
mode = argv[7] if len(argv) > 7 else "orbit"  # orbit | hd

head, bfly = S.build()
os.makedirs(outdir, exist_ok=True)

def setup_cycles_device(sc):
    """BLENDER_DEVICE=cpu (default) | gpu | optix | cuda.
    GPU modes enable all matching Cycles devices (RTX 4090: OPTIX preferred)."""
    want = os.environ.get("BLENDER_DEVICE", "cpu").lower()
    if want == "cpu":
        sc.cycles.device = 'CPU'
        return
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in (['OPTIX', 'CUDA'] if want in ("gpu", "optix") else ['CUDA']):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            enabled = [d for d in prefs.devices if d.type == backend]
            if enabled:
                for d in prefs.devices:
                    d.use = d.type == backend
                sc.cycles.device = 'GPU'
                print(f"Cycles device: GPU ({backend}, "
                      f"{[d.name for d in enabled]})", flush=True)
                return
        except Exception as e:
            print(f"Cycles {backend} unavailable: {e}", flush=True)
    print("WARNING: no GPU Cycles device found, falling back to CPU", flush=True)
    sc.cycles.device = 'CPU'

sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.samples = samples
setup_cycles_device(sc)
sc.cycles.use_denoising = (mode != "hd")
if mode == "hd":  # denoiser costs ~15 s/photo at HD; 4 samples + patch MVS is fine
    sc.cycles.max_bounces = 3; sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2; sc.cycles.transparent_max_bounces = 2
    sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    sc.render.use_persistent_data = True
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
def hd_positions(count):
    """Three front-hemisphere rings (wall is at -Y, fences at +-X, so a full
    orbit puts cameras behind them -- those views never registered).
    Wide garden ring + mid ring + close subject ring for cat/butterfly detail."""
    rings = [  # (fraction, radius range, z range, azimuth span deg)
        (1/3, (3.7, 4.4), (1.7, 2.8), (-35, 215)),
        (1/3, (2.7, 3.1), (1.25, 2.0), (-25, 205)),
        (1/3, (2.0, 2.35), (1.05, 1.95), (-15, 195)),
    ]
    out = []
    for frac, (r0, r1), (z0, z1), (a0, a1) in rings:
        n = max(1, round(count * frac))
        for j in range(n):
            u = j / max(n - 1, 1)
            az = math.radians(a0 + (a1 - a0) * u + 4 * math.sin(j * 2.3))
            r = r0 + (r1 - r0) * (0.5 + 0.5 * math.sin(j * 1.7))
            z = z0 + (z1 - z0) * (0.5 + 0.5 * math.cos(j * 1.3))
            out.append((az, r, z))
    return out[:count] if len(out) >= count else out

positions = hd_positions(count) if mode == "hd" else None
n_shots = len(positions) if positions else count
for i in range(n_shots):
    if positions:
        az, r, z = positions[i]
    else:
        az = 2*math.pi*i/count + 0.35*math.sin(i*2.7)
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
    if os.path.exists(sc.render.filepath) and os.environ.get("RESUME"):
        print(f"SKIP existing {i+1}/{n_shots}", flush=True)
    else:
        bpy.ops.render.render(write_still=True)
    poses.append({"file": f"photo_{i:03d}.png", "location": list(pos),
                  "rotation_euler": list(cam.rotation_euler),
                  "focus_distance": cam_data.dof.focus_distance})
    print(f"RENDERED {i+1}/{n_shots} f/{fstop}", flush=True)

with open(os.path.join(outdir, "poses.json"), "w") as f:
    json.dump({"focal_mm": 43, "sensor_width_mm": 36, "fstop": fstop,
               "resolution": [W, H], "poses": poses}, f, indent=1)
if save_blend:
    bpy.ops.wm.save_as_mainfile(filepath=save_blend)
print("CAPTURE DONE", outdir)
