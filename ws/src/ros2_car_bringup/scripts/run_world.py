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


def add_fault(world, fault):
    if fault['type'] != 'missing':
        raise ValueError(f'unknown type of fault: {fault}')
    part, = (i for i in world.iterfind('include') if i.findtext('name') == fault['name'])
    world.remove(part)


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
