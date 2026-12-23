"""Makes the Gazebo models in ws/src/ros2_car_description/models/ from the downloads in data/candidates/.

Usage: blender -b --python-exit-code 1 -P scripts/prepare_models.py [-- <model> ...]   (no names = all)

Machines and tools: zero is the middle of the floor side, the front looks to -y. Pipe pieces keep the
zero of the download: a connecting end on the middle line of the pipe, so pieces can be joined by
numbers. The collision shape is one box or cylinder around the visible shape.
"""
import math
import pathlib
import shutil
import subprocess
import sys

import bpy
from mathutils import Matrix, Vector

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'data/candidates'
PACKAGE = ROOT / 'ws/src/ros2_car_description'
MODELS = PACKAGE / 'models'

# model: (Poly Haven name, collision shape, axis to lay it flat). 2K textures when downloaded, else 1K.
OBJECTS = {
    'compressor': ('old_military_compressor', 'box', None),
    'barrel_red': ('Barrel_01', 'cylinder', None),
    'barrel_blue_plastic': ('Barrel_02', 'cylinder', None),
    'barrel_blue_steel': ('barrel_03', 'cylinder', None),
    'propane_tank': ('propane_tank', 'cylinder', None),
    'utility_box_blue': ('utility_box_01', 'box', None),
    'utility_box_green': ('utility_box_02', 'box', None),
    'power_box': ('power_box_01', 'box', None),
    'desk': ('metal_office_desk', 'box', None),
    'screen': ('Television_01', 'box', None),
    'rack': ('worn_metal_rack', 'box', None),
    'tool_cart': ('tool_cart', 'box', None),
    'tool_chest': ('metal_tool_chest', 'box', None),
    'toolbox': ('metal_toolbox', 'box', None),
    'adjustable_wrench': ('adjustable_wrench', 'box', 'X'),
    'pipe_wrench': ('pipe_wrench', 'box', 'X'),
    'crowbar': ('crowbar_01', 'box', 'Y'),
    'sledgehammer': ('sledgehammer_01', 'box', 'X'),
    'drill': ('Drill_01', 'box', None),
    'jerrycan_metal': ('metal_jerrycan', 'box', None),
    'jerrycan_plastic': ('plastic_jerrycan', 'box', None),
    'fire_extinguisher': ('korean_fire_extinguisher_01', 'box', None),
    'wet_floor_sign': ('WetFloorSign_01', 'box', None),
}
# Fuel: file, scale, box around it in the file's own metres (low corner, high corner), textures.
# The generator is 11.2 m long in its file and the valve 3.1 m tall. At 0.32 the generator fits the
# pipe island; at 0.5 the valve's flange is as wide as the flanged pipes (0.21 m).
FUEL = {
    'pump': ('Pump/meshes/pump.dae', 1, (-0.242, -0.745, 0), (0.242, 0.745, 0.682)),
    'valve': ('Valve/meshes/Valve.dae', 0.5, (-0.305, -0.706, 0), (0.305, 0.211, 3.112)),
    'generator': ('Generator/base_visual.glb', 0.32, None, None),
    'console': ('Control_Console/meshes/console.dae', 1, (-0.894, -0.657, 0), (0.894, 0.343, 2.625)),
}
STRAIGHT = ['20cm', '40cm', '60cm', '100cm', '200cm', 'thin_20cm', 'thin_60cm', 'thin_100cm', 'thin_200cm']
SHAPED = ['turn_short', 'turn_long', 'junction_t', 'junction_x', 's_curve_2', 'to_thin', 'valve_large',
          'valve_small_1', 'support', 'support_long', 'thin_turn_short', 'thin_junction_t', 'thin_valve_1',
          'thin_support']
FLANGED = {'flanged_straight_86cm': '01', 'flanged_straight_195cm': '02', 'flanged_offset': '03',
           'flanged_elbow': '04', 'flanged_uturn': '05', 'flanged_tee': '06', 'flanged_cross': '07',
           'flanged_valve': '08'}
# mesh file: (Poly Haven name, {model: name in the download})
PIPES = {f'pipes_{kind}.glb': ('modular_pipes', {f'pipe_{kind}_{p}': f'pipe_{p}_{kind}' for p in STRAIGHT + SHAPED})
         for kind in ('metal', 'pvc')}
PIPES['pipes_flanged.glb'] = ('modular_industrial_pipes_01',
                              {m: f'modular_industrial_pipes_01_pipe{n}' for m, n in FLANGED.items()})


def load(name):
    """Import a Poly Haven model into an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    folder = SOURCE / 'polyhaven_2k' / name
    if not folder.is_dir():
        folder = SOURCE / 'polyhaven' / name
    bpy.ops.import_scene.gltf(filepath=str(folder / f'{name}.gltf'))
    return [o for o in bpy.data.objects if o.type == 'MESH']


def bounds(o):
    points = [v.co for v in o.data.vertices]
    return (Vector([min(p[i] for p in points) for i in range(3)]),
            Vector([max(p[i] for p in points) for i in range(3)]))


def bake(o, matrix):
    """Put the place and turn of an object into its points."""
    o.data = o.data.copy()
    o.data.transform(matrix)
    o.parent = None
    o.matrix_world = Matrix()


def export(path, objects):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    # Gazebo does not turn glTF files upright, so they are written with z up.
    bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_yup=False)


def write_model(name, visual, lo, hi, shape='box', description=''):
    """model.config and model.sdf, with a collision shape around the box lo..hi."""
    folder = MODELS / name
    folder.mkdir(parents=True, exist_ok=True)
    size, middle = hi - lo, (lo + hi) / 2
    turn = '0 0 0'
    if shape == 'cylinder':
        along = max(range(3), key=lambda i: size[i])
        turn = ['0 1.570796 0', '1.570796 0 0', '0 0 0'][along]
        radius = max(size[i] for i in range(3) if i != along) / 2
        geometry = f'<cylinder><radius>{radius:.4f}</radius><length>{size[along]:.4f}</length></cylinder>'
    else:
        geometry = f'<box><size>{size.x:.4f} {size.y:.4f} {size.z:.4f}</size></box>'
    (folder / 'model.config').write_text(f'''<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>{description} Source and licence: CREDITS.md.</description>
</model>
''')
    (folder / 'model.sdf').write_text(f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <pose>{middle.x:.4f} {middle.y:.4f} {middle.z:.4f} {turn}</pose>
        <geometry>{geometry}</geometry>
      </collision>
{visual}
    </link>
  </model>
</sdf>
''')
    print(f'MODEL {name}: {size.x:.2f} x {size.y:.2f} x {size.z:.2f} m')


def mesh_visual(uri, scale=1, pose='0 0 0 0 0 0', extra='', submesh=''):
    scale = f'<scale>{scale} {scale} {scale}</scale>' if scale != 1 else ''
    submesh = f'<submesh><name>{submesh}</name></submesh>' if submesh else ''
    return f'''      <visual name="visual">
        <pose>{pose}</pose>
        <geometry><mesh><uri>{uri}</uri>{scale}{submesh}</mesh></geometry>{extra}
      </visual>'''


def poly_haven(name):
    source, shape, lay = OBJECTS[name]
    objects = load(source)
    for o in objects:
        bake(o, o.matrix_world.copy())
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    if len(objects) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    if lay:
        bake(o, Matrix.Rotation(math.pi / 2, 4, lay))
    lo, hi = bounds(o)
    bake(o, Matrix.Translation((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)))
    o.name = o.data.name = name
    export(MODELS / name / 'meshes' / f'{name}.glb', [o])
    write_model(name, mesh_visual(f'meshes/{name}.glb'), *bounds(o), shape, f'Poly Haven "{source}".')


def fuel(name):
    file, scale, lo, hi = FUEL[name]
    source = SOURCE / 'fuel' / file
    target = MODELS / name
    if name == 'generator':  # its file is z-up already, so Blender's own turn is undone
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(source))
        back = Matrix.Rotation(-math.pi / 2, 4, 'X')
        points = [back @ o.matrix_world @ v.co for o in bpy.data.objects if o.type == 'MESH' for v in o.data.vertices]
        lo = [min(p[i] for p in points) for i in range(3)]
        hi = [max(p[i] for p in points) for i in range(3)]
    lo, hi = Vector(lo) * scale, Vector(hi) * scale
    shift = Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z))
    if source.suffix == '.dae':  # the pictures go next to the mesh, the first place where Gazebo looks
        (target / 'meshes').mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target / 'meshes')
        for picture in (source.parent.parent / 'materials/textures').iterdir():
            shutil.copy(picture, target / 'meshes')
        uri = f'meshes/{source.name}'
    else:
        (target / 'meshes').mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target / 'meshes/generator.glb')
        uri = 'meshes/generator.glb'
    extra = ''
    if name == 'pump':
        maps = ''.join(f'\n            <{tag}_map>meshes/pump_{file}.png</{tag}_map>' for tag, file in
                       (('albedo', 'albedo'), ('normal', 'normal'), ('roughness', 'roughness'), ('metalness', 'metallic')))
        extra = f'''
        <material>
          <diffuse>1 1 1 1</diffuse><specular>1 1 1 1</specular>
          <pbr><metal>{maps}
          </metal></pbr>
        </material>'''
    pose = f'{shift.x:.4f} {shift.y:.4f} {shift.z:.4f} 0 0 0'
    visual = mesh_visual(uri, scale, pose, extra)
    if name == 'valve':  # its colour picture has 16 bits per colour, which Gazebo shows far too pale
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', source.parent.parent / 'materials/textures/Valve.png',
                        '-pix_fmt', 'rgb24', target / 'meshes/Valve.png'], check=True)
        mesh = target / 'meshes/Valve.dae'
        mesh.write_text(mesh.read_text().replace('../materials/textures/', ''))
    if name == 'console':  # its back wall is a plain box in the download too
        visual += f'''
      <visual name="back">
        <pose>{shift.x:.4f} {0.29388 + shift.y:.4f} 1.3011 0 0 0</pose>
        <geometry><box><size>1.78 0.05 2.6022</size></box></geometry>
        <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material>
      </visual>'''
    write_model(name, visual, lo + shift, hi + shift, 'box', f'Gazebo Fuel "{file.split("/")[0]}", scale {scale}.')


def pipes(file, wanted):
    source, pieces = PIPES[file]
    load(source)
    chosen = []
    for model, piece in pieces.items():
        o = bpy.data.objects[piece]
        bake(o, Matrix())  # keeps the points around the piece's own zero
        o.name = o.data.name = model
        chosen.append(o)
        if model in wanted:
            straight = 'cm' in model
            write_model(model, mesh_visual(f'model://ros2_car_description/meshes/{file}', submesh=model),
                        *bounds(o), 'cylinder' if straight else 'box', f'Poly Haven "{source}", piece {piece}.')
    export(PACKAGE / 'meshes' / file, chosen)


everything = [*OBJECTS, *FUEL, *(m for _, pieces in PIPES.values() for m in pieces)]
names = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else everything
if unknown := set(names) - set(everything):
    sys.exit(f'Unknown: {sorted(unknown)}')
for name in names:
    if name in OBJECTS:
        poly_haven(name)
    elif name in FUEL:
        fuel(name)
for file, (_, pieces) in PIPES.items():
    if set(pieces) & set(names):
        pipes(file, names)
