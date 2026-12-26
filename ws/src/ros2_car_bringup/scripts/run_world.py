"""Changes the frozen room as a run file says: the lamps, the loose things, the dry marks on the
floor, and the faults of a test or tuning run.

The room files stay as they are; only the finished world in memory changes. scripts/make_run.py writes run files.
"""
import math
import xml.etree.ElementTree as ET

import xacro
import yaml

CART, TOOLS = 'tool_cart', ('cart_drill', 'cart_wrench')  # the tools lie on the cart and move with it
HOOK = 0.5  # m, the hook of the hose above the zero of its model
FILES = 'model://ros2_car_description'
MARK = '''<model name="{name}"><static>true</static><pose degrees="true">{x} {y} 0.004 0 0 {turn}</pose>
  <link name="link"><visual name="visual"><cast_shadows>false</cast_shadows>
    <geometry><mesh><uri>{files}/meshes/decal_1x1.obj</uri><scale>{size} {size} 1</scale></mesh></geometry>
    <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>
      <pbr><metal><albedo_map>{files}/textures/{picture}.png</albedo_map><roughness>1</roughness><metalness>0</metalness></metal></pbr></material>
  </visual></link></model>'''
# The dark oil of worlds/test_look.sdf: 1 mm thick, no shadow, nothing to bump into. It lies just above the painted stains.
PUDDLE = '''<model name="{name}"><static>true</static><pose>{x} {y} 0.005 0 0 0</pose>
  <link name="link"><visual name="visual"><cast_shadows>false</cast_shadows>
    <geometry><polyline><height>0.001</height>{points}</polyline></geometry>
    <material><ambient>0.008 0.007 0.006 1</ambient><diffuse>0.008 0.007 0.006 1</diffuse><specular>1 1 1 1</specular>
      <pbr><metal><roughness>0.15</roughness><metalness>0</metalness><environment_map>{files}/textures/boiler_room_dim.dds</environment_map></metal></pbr></material>
  </visual></link></model>'''
# Outlines of a puddle: width for a length of 1, then waves on a circle (how many, how high, from where in radians).
OUTLINES = {'round': (0.85, ((2, 0.08, 0.4), (3, 0.07, 2.0), (5, 0.04, 1.0))),
            'long': (0.45, ((2, 0.10, 0.0), (3, 0.10, 1.2), (4, 0.06, 0.5), (7, 0.03, 0.0))),
            'lobes': (0.80, ((2, 0.08, 1.0), (3, 0.20, 0.3), (5, 0.08, 2.2))),
            'tail': (0.55, ((1, 0.30, 0.0), (2, 0.22, 0.2), (3, 0.12, 0.5), (6, 0.03, 0.0)))}


def set_light(world, brightness, lamp_off):
    """brightness: of all lamps, 1 = as in the room. lamp_off: number of the lamp that is off, or None."""
    for light in world.iter('light'):
        if light.get('name').startswith('lamp_'):
            power = light.find('intensity')
            if light.get('name').startswith(f'lamp_{lamp_off}_'):
                power.text = '0'
            elif brightness != 1:
                power.text = str(float(power.text) * brightness)
    if lamp_off is not None:
        world.find(f"model[@name='lamp_{lamp_off}']//visual[@name='glass']//emissive").text = '0 0 0 1'


def move(world, name, x=0, y=0, turn=0):
    """x, y in metres from its place in the room, turn in degrees."""
    if not (x or y or turn):
        return
    poses = {i.findtext('name'): i.find('pose') for i in world.iter('include')}
    x0, y0, *_ = (float(v) for v in poses[name].text.split())
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    for part in (name, *(TOOLS if name == CART else ())):
        px, py, pz, roll, pitch, yaw = (float(v) for v in poses[part].text.split())
        if name == 'hose':  # hangs flat on the wall, with its back to it, and turns around its hook
            new = px + x + HOOK * s, py, pz + HOOK * (1 - c), roll, pitch + turn, yaw
        else:
            dx, dy = px - x0, py - y0  # from the middle of the cart to its tool
            new = x0 + x + c * dx - s * dy, y0 + y + s * dx + c * dy, pz, roll, pitch, yaw + turn
        poses[part].text = ' '.join(f'{v:.4f}' for v in new)


def puddle_outline(outline, long, turn):
    """Corner points of a puddle (metres, turned by `turn` degrees), around the middle of the box that holds them."""
    wide, waves = OUTLINES[outline]
    angles = [2 * math.pi * i / 48 for i in range(48)]
    radii = [1 + sum(high * math.cos(n * a + start) for n, high, start in waves) for a in angles]
    points = [(r * math.cos(a), r * math.sin(a)) for r, a in zip(radii, angles)]

    def middle_and_size(values):
        return (max(values) + min(values)) / 2, max(values) - min(values)
    (mx, sx), (my, sy) = (middle_and_size(v) for v in zip(*points))
    points = [((x - mx) / sx * long, (y - my) / sy * long * wide) for x, y in points]
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    points = [(c * x - s * y, s * x + c * y) for x, y in points]
    mx, my = (middle_and_size(v)[0] for v in zip(*points))
    return [(x - mx, y - my) for x, y in points]


def add_fault(world, fault):
    """missing: the part goes. puddle: oil on the floor. tool: a new one when the fault has a `model`, else one of the room moves."""
    kind, name = fault['type'], fault['name']
    parts = {i.findtext('name'): i for i in world.iterfind('include')}
    if kind == 'missing':
        world.remove(parts[name])
    elif kind == 'tool':
        pose = ' '.join(str(v) for v in fault['pose'])
        if 'model' in fault:
            world.append(ET.fromstring(f'<include><uri>{FILES}/models/{fault["model"]}</uri><name>{name}</name>'
                                       f'<pose degrees="true">{pose}</pose></include>'))
        else:
            parts[name].find('pose').text = pose
    elif kind == 'puddle':
        points = puddle_outline(fault['outline'], fault['long'], fault['turn'])
        text = ''.join(f'<point>{x:.4f} {y:.4f}</point>' for x, y in (*points, points[0]))
        world.append(ET.fromstring(PUDDLE.format(name=name, x=fault['place'][0], y=fault['place'][1], points=text, files=FILES)))
    else:
        raise ValueError(f'unknown type of fault: {fault}')


def change(world, run):
    set_light(world, run['light']['brightness'], run['light']['lamp_off'])
    for name, how in run['things'].items():
        move(world, name, **how)
    for i, mark in enumerate(run['marks']):
        world.append(ET.fromstring(MARK.format(name=f'dry_mark_{i + 1}', files=FILES, **mark)))
    for fault in run.get('faults', []):
        add_fault(world, fault)


def load(path, run_file=''):
    """The world file with its look put in, changed by the run file when there is one."""
    tree = ET.ElementTree(ET.fromstring(xacro.process_file(path).toxml()))
    if run_file:
        with open(run_file) as f:
            change(tree.find('world'), yaml.safe_load(f))
    return tree
