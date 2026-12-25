"""Give the modern Can scene the floor, walls and lights of the recorded demonstrations.

The demonstrations were recorded with an older robosuite: wood-tile floor,
cream walls and two lights. robosuite 1.5.1 draws a grey floor, grey walls and
one brighter light, so a policy sees images unlike its training data. Only
these visual elements change; physics, cameras and object placement do not.

    with demonstration_look():
        environment, configuration = make_environment(metadata, max_steps)
"""
from contextlib import contextmanager
import xml.etree.ElementTree as ElementTree

# Copied from the ``model_file`` stored with the recorded demonstrations.
TEXTURES = {'texplane': ('light-gray-floor-tile.png', 'wood-tiles.png'),
            'tex-light-gray-plaster': ('light-gray-plaster.png', 'cream-plaster.png')}
LIGHTS = tuple(dict(pos=position, dir='0 -0.14834 -0.988936', castshadow='false', diffuse='0.8 0.8 0.8')
               for position in ('1 1 4', '-3 -3 4'))


def _file(texture):
    return texture.get('file', '').replace('\\', '/').rsplit('/', 1)[-1]


def apply_demonstration_look(xml):
    """Edited copy of a modern Can MJCF; refuses a scene it does not recognise."""
    root = ElementTree.fromstring(xml)
    for name, (modern, recorded) in TEXTURES.items():
        found = [t for t in root.iter('texture') if t.get('name') == name and _file(t) == modern]
        if len(found) != 1: raise ValueError(f'Expected one {name} texture using {modern}; found {len(found)}')
        path = found[0].get('file'); found[0].set('file', path[:-len(modern)]+recorded)
    world = root.find('worldbody'); lights = world.findall('light')
    if not lights: raise ValueError('Expected scene lights in the worldbody')
    for light in lights: world.remove(light)
    for light in LIGHTS: ElementTree.SubElement(world, 'light', light)
    return ElementTree.tostring(root, encoding='unicode')


def recording_has_this_look(xml):
    """True when a recorded ``model_file`` uses exactly the floor, walls and lights above."""
    root = ElementTree.fromstring(xml)
    files = {_file(t) for t in root.iter('texture')}
    numbers = lambda light, key: tuple(float(v) for v in light.get(key, 'nan').split())
    keys = ('pos', 'dir', 'diffuse')
    lights = [tuple(numbers(light, key) for key in keys) for light in root.find('worldbody').findall('light')]
    return {new for _, new in TEXTURES.values()} <= files and lights == [tuple(numbers(light, key) for key in keys) for light in LIGHTS]


@contextmanager
def demonstration_look(enabled=True):
    """Can environments constructed inside this block get the recorded look, also after later resets."""
    if not enabled:
        yield; return
    from robosuite.environments.manipulation.pick_place import PickPlace
    inherited = PickPlace.edit_model_xml; own = 'edit_model_xml' in vars(PickPlace)
    PickPlace.edit_model_xml = lambda self, xml: apply_demonstration_look(inherited(self, xml))
    try: yield
    finally:
        if own: PickPlace.edit_model_xml = inherited
        else: del PickPlace.edit_model_xml
