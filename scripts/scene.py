"""Procedural garden scene: cat mid-leap chasing a butterfly. Blender 4.2."""
import bpy, math, random
from mathutils import Vector

random.seed(7)

def clean():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for d in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights):
        pass

def mat(name, color, rough=0.85, metallic=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    return m

def tex_mat(name, kind, c1, c2, scale=5.0, rough=0.9):
    """Procedural texture material for SIFT-friendly detail."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    tc = nt.nodes.new("ShaderNodeTexCoord")
    if kind == "checker":
        tex = nt.nodes.new("ShaderNodeTexChecker")
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Color1"].default_value = (*c1, 1)
        tex.inputs["Color2"].default_value = (*c2, 1)
        nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    elif kind == "noise":
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Detail"].default_value = 6.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*c1, 1)
        ramp.color_ramp.elements[1].color = (*c2, 1)
        nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    elif kind == "wave":  # tabby stripes
        tex = nt.nodes.new("ShaderNodeTexWave")
        tex.wave_type = 'BANDS'; tex.bands_direction = 'X'
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Distortion"].default_value = 2.0
        tex.inputs["Detail"].default_value = 3.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = (*c1, 1)
        ramp.color_ramp.elements[1].position = 0.65
        ramp.color_ramp.elements[1].color = (*c2, 1)
        nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    elif kind == "brick":
        tex = nt.nodes.new("ShaderNodeTexBrick")
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Color1"].default_value = (*c1, 1)
        tex.inputs["Color2"].default_value = (*c2, 1)
        tex.inputs["Mortar"].default_value = (0.75, 0.72, 0.68, 1)
        nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m

def ellipsoid(name, loc, scale, material, rot=(0,0,0)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, location=loc)
    o = bpy.context.active_object; o.name = name
    o.scale = scale; o.rotation_euler = rot
    bpy.ops.object.shade_smooth()
    if material: o.data.materials.append(material)
    return o

def box(name, loc, scale, material, rot=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.active_object; o.name = name
    o.dimensions = scale; o.rotation_euler = rot
    if material: o.data.materials.append(material)
    return o

def cylinder_between(name, p1, p2, radius, material):
    p1, p2 = Vector(p1), Vector(p2)
    mid = (p1 + p2) / 2; d = p2 - p1
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=radius, depth=d.length, location=mid)
    o = bpy.context.active_object; o.name = name
    o.rotation_mode = 'QUATERNION'
    o.rotation_quaternion = Vector((0,0,1)).rotation_difference(d.normalized())
    bpy.ops.object.shade_smooth()
    if material: o.data.materials.append(material)
    return o

def cone(name, loc, r, h, material, rot=(0,0,0)):
    bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=r, radius2=0.0, depth=h, location=loc)
    o = bpy.context.active_object; o.name = name; o.rotation_euler = rot
    if material: o.data.materials.append(material)
    return o

def build_cat():
    tabby = tex_mat("tabby", "wave", (0.85,0.45,0.15), (0.45,0.20,0.06), scale=14)
    cream = mat("cream", (0.95,0.88,0.75))
    pink = mat("pink", (0.9,0.45,0.5))
    dark = mat("dark", (0.05,0.04,0.04), rough=0.4)
    green_eye = mat("eye", (0.15,0.6,0.25), rough=0.25)
    # Body leaping toward +X, nose-up pitch. Cat center ~origin, height ~0.85
    pitch = math.radians(-22)  # rotation about Y tilts +X up when negative? verify visually
    body = ellipsoid("cat_body", (0,0,0.85), (0.42,0.17,0.19), tabby, rot=(0,pitch,0))
    ellipsoid("cat_chest", (0.30,0,1.02), (0.20,0.16,0.18), tabby)
    ellipsoid("cat_belly", (0.05,0,0.72), (0.34,0.14,0.13), cream, rot=(0,pitch,0))
    # Head at front-top, looking at butterfly (+X, up)
    head_c = (0.55,0,1.22)
    ellipsoid("cat_head", head_c, (0.17,0.16,0.155), tabby)
    ellipsoid("cat_muzzle", (0.70,0,1.16), (0.09,0.09,0.07), cream)
    ellipsoid("cat_nose", (0.785,0,1.20), (0.025,0.03,0.02), pink)
    for s in (-1,1):
        cone(f"cat_ear{s}", (0.48,0.10*s,1.40), 0.065, 0.16, tabby,
             rot=(math.radians(18*s), math.radians(-12), 0))
        cone(f"cat_ear_in{s}", (0.50,0.10*s,1.39), 0.035, 0.10, pink,
             rot=(math.radians(18*s), math.radians(-12), 0))
        ellipsoid(f"cat_eye{s}", (0.695,0.075*s,1.28), (0.035,0.035,0.045), green_eye)
        ellipsoid(f"cat_pupil{s}", (0.725,0.075*s,1.28), (0.012,0.012,0.035), dark)
    # Front legs reaching forward/up toward butterfly, paws open
    for s in (-1,1):
        shoulder = (0.32,0.13*s,0.98); elbow=(0.58,0.16*s,1.10); paw=(0.86,0.18*s,1.30)
        cylinder_between(f"cat_fleg{s}", shoulder, elbow, 0.055, tabby)
        cylinder_between(f"cat_ffore{s}", elbow, paw, 0.045, tabby)
        ellipsoid(f"cat_fpaw{s}", paw, (0.075,0.06,0.05), cream)
        for t in range(3):
            ellipsoid(f"cat_toe{s}_{t}", (0.93,0.18*s+(t-1)*0.04,1.32), (0.03,0.018,0.018), cream)
    # Hind legs trailing back/down, pushing off
    for s in (-1,1):
        hip=(-0.32,0.13*s,0.72); knee=(-0.55,0.18*s,0.48); paw=(-0.78,0.20*s,0.30)
        ellipsoid(f"cat_thigh{s}", (-0.42,0.15*s,0.62), (0.20,0.09,0.11), tabby,
                  rot=(0,math.radians(35),0))
        cylinder_between(f"cat_hleg{s}", knee, paw, 0.045, tabby)
        ellipsoid(f"cat_hpaw{s}", (-0.84,0.20*s,0.28), (0.09,0.05,0.04), cream)
    # Tail: curved chain of segments streaming behind, striped
    pts = [(-0.40,0,0.95),(-0.62,0.05,1.02),(-0.82,0.10,1.18),(-0.95,0.12,1.40),(-1.0,0.10,1.62)]
    for i in range(len(pts)-1):
        cylinder_between(f"cat_tail{i}", pts[i], pts[i+1], 0.045-0.006*i, tabby)
    ellipsoid("cat_tailtip", pts[-1], (0.05,0.05,0.07), cream)
    return Vector(head_c)

def build_butterfly():
    # Ahead of paws, slightly above: (1.15, 0.05, 1.55)
    c = Vector((1.18, 0.05, 1.58))
    wing_mat = tex_mat("wing", "checker", (0.15,0.35,0.95), (0.98,0.55,0.10), scale=9, rough=0.6)
    wing2_mat = tex_mat("wing2", "noise", (0.55,0.15,0.85), (0.98,0.85,0.20), scale=7, rough=0.6)
    dark = mat("bfly_body", (0.08,0.06,0.10), rough=0.5)
    ellipsoid("bfly_body", tuple(c), (0.035,0.03,0.11), dark, rot=(math.radians(70),0,0))
    ellipsoid("bfly_head", tuple(c+Vector((0.02,0,0.11))), (0.035,0.035,0.035), dark)
    for s in (-1,1):
        # upper + lower wings as flattened ellipsoids, raised V
        ellipsoid(f"bfly_wing_up{s}", tuple(c+Vector((-0.02,0.17*s,0.10))),
                  (0.16,0.17,0.012), wing_mat, rot=(math.radians(38*s),math.radians(-15),math.radians(20*s)))
        ellipsoid(f"bfly_wing_lo{s}", tuple(c+Vector((-0.10,0.13*s,-0.02))),
                  (0.12,0.13,0.012), wing2_mat, rot=(math.radians(30*s),math.radians(10),math.radians(-15*s)))
        cylinder_between(f"bfly_ant{s}", tuple(c+Vector((0.02,0.015*s,0.13))),
                         tuple(c+Vector((0.12,0.09*s,0.26))), 0.006, dark)
        ellipsoid(f"bfly_ant_tip{s}", tuple(c+Vector((0.12,0.09*s,0.26))), (0.016,0.016,0.016), dark)
    return c

def build_garden():
    grass = tex_mat("grass", "noise", (0.10,0.35,0.08), (0.35,0.62,0.18), scale=9)
    box("ground", (0,0,-0.05), (16,16,0.1), grass)
    # checker patio under cat
    patio = tex_mat("patio", "checker", (0.82,0.78,0.70), (0.35,0.33,0.38), scale=6)
    box("patio", (0.2,0,0.011), (4.6,3.6,0.022), patio)
    # brick wall behind (-Y) and fence sides
    brick = tex_mat("brick", "brick", (0.62,0.25,0.16), (0.75,0.38,0.22), scale=3.2)
    box("wall", (0,-3.4,1.5), (10,0.3,3.0), brick)
    # posters / signs on wall: colorful checker panels
    for i,(x,c1,c2) in enumerate([(-2.6,(0.9,0.15,0.15),(0.95,0.9,0.85)),
                                  (0.0,(0.1,0.3,0.85),(0.95,0.8,0.1)),
                                  (2.6,(0.1,0.65,0.3),(0.9,0.4,0.85))]):
        pm = tex_mat(f"poster{i}", "checker", c1, c2, scale=7)
        box(f"poster{i}", (x,-3.22,1.75), (1.3,0.04,1.1), pm)
    wood = tex_mat("wood", "noise", (0.45,0.30,0.16), (0.62,0.45,0.26), scale=5)
    for side in (-1,1):
        for i in range(11):
            box(f"fence{side}_{i}", (side*4.6, -3.2+i*0.62, 0.75), (0.08,0.5,1.5), wood)
    # bushes, tree
    leaf = tex_mat("leaf", "noise", (0.06,0.30,0.08), (0.25,0.55,0.15), scale=11)
    for i,(x,y,s) in enumerate([(-3.4,-2.6,0.8),(3.5,-2.7,0.9),(-3.8,1.8,0.7),(3.9,2.0,0.75),(-2.8,3.2,0.65),(3.0,3.3,0.7)]):
        ellipsoid(f"bush{i}", (x,y,s*0.75), (s,s*0.85,s*0.75), leaf)
    trunk_m = tex_mat("trunk", "noise", (0.30,0.19,0.10), (0.48,0.34,0.20), scale=6)
    cylinder_between("trunk", (-3.2,2.9,0), (-3.05,2.9,2.2), 0.17, trunk_m)
    ellipsoid("canopy", (-3.0,2.9,2.9), (1.25,1.15,0.95), leaf)
    ellipsoid("canopy2", (-2.3,2.7,2.5), (0.8,0.75,0.65), leaf)
    # flowers: many small colored heads on stems (feature texture)
    cols = [(0.92,0.15,0.2),(0.98,0.8,0.1),(0.9,0.4,0.85),(0.95,0.95,0.95),(0.98,0.5,0.1),(0.45,0.3,0.95)]
    fmats = [mat(f"flower{i}", c, rough=0.6) for i,c in enumerate(cols)]
    stem = mat("stem", (0.12,0.42,0.12))
    n = 0
    for _ in range(90):
        x = random.uniform(-4.2,4.2); y = random.uniform(-3.0,3.6)
        if abs(x-0.2) < 2.4 and abs(y) < 1.9:  # keep patio clear
            continue
        h = random.uniform(0.25,0.55)
        cylinder_between(f"stem{n}", (x,y,0), (x,y,h), 0.012, stem)
        ellipsoid(f"flower{n}", (x,y,h+0.04), (0.055,0.055,0.045), fmats[n % len(fmats)])
        n += 1
    # terracotta pots + watering can-ish props, stepping stones
    terra = mat("terra", (0.72,0.35,0.18))
    for i,(x,y) in enumerate([(2.5,-2.4),(-2.4,-2.5),(3.4,0.9)]):
        cone(f"pot{i}", (x,y,0.24), 0.30, 0.48, terra, rot=(math.pi,0,0))
        ellipsoid(f"potplant{i}", (x,y,0.62), (0.34,0.34,0.28), leaf)
    stone = tex_mat("stone", "noise", (0.55,0.55,0.58), (0.78,0.77,0.74), scale=4)
    for i in range(5):
        ellipsoid(f"stone{i}", (-1.8+i*0.95, 2.55+0.15*math.sin(i*2.1), 0.03),
                  (0.38,0.30,0.045), stone)
    # ball of yarn + toy mouse near cat (color pops)
    yarn = tex_mat("yarn", "wave", (0.85,0.15,0.35), (0.55,0.05,0.20), scale=22)
    ellipsoid("yarn", (-1.5,1.15,0.17), (0.17,0.17,0.17), yarn)
    # sky handled by world; sun + fill
    bpy.ops.object.light_add(type='SUN', location=(4,-3,7))
    sun = bpy.context.active_object; sun.data.energy = 4.2
    sun.rotation_euler = (math.radians(52), math.radians(18), math.radians(35))
    bpy.ops.object.light_add(type='AREA', location=(-3,4,4))
    fill = bpy.context.active_object; fill.data.energy = 260; fill.data.size = 4
    fill.rotation_euler = (math.radians(55), 0, math.radians(-140))
    world = bpy.data.worlds['World']; world.use_nodes = True
    bg = world.node_tree.nodes['Background']
    bg.inputs[0].default_value = (0.45,0.65,0.92,1); bg.inputs[1].default_value = 0.65

def build():
    clean()
    build_garden()
    head = build_cat()
    bfly = build_butterfly()
    return head, bfly

if __name__ == "__main__":
    build()
