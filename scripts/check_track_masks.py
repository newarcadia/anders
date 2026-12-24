"""Run Blender in background with --python-exit-code 1 --python scripts/check_track_masks.py -- FILE.ugx ..."""

import importlib.util
from pathlib import Path
import sys
import tempfile

import bpy

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('anders', root / '__init__.py')
addon = importlib.util.module_from_spec(spec)
sys.modules['anders'] = addon
spec.loader.exec_module(addon)
addon.register()

from anders.src.formats.track_masks import MASKS
from anders.src.ugx.read import parse_ugx
from anders.src.ugx.scene import ugx_armature_for
from anders.src.ugx.scene_export import export_ugx_copy
from anders.src.ugx.scene_import import import_ugx


def native(path):
    return {bone.name: bone.track_masks for bone in parse_ugx(str(path)).granny_info.bones}


def snapshot(rig):
    return {bone['hwek_ugx_source_name']: {
        key: getattr(bone, prop) for key, (prop, _) in MASKS.items()
        if getattr(bone, prop + '_override')
    } for bone in rig.data.bones}


def check(path):
    obj = import_ugx(str(path))
    rig = ugx_armature_for(obj)
    assert snapshot(rig) == native(path)
    bone = next((b for b in rig.data.bones if b.anders_upper_body_override), rig.data.bones[-1])
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / path.name

        def verify():
            expected = snapshot(rig)
            export_ugx_copy(obj, str(output))
            assert native(output) == expected
            assert snapshot(ugx_armature_for(import_ugx(str(output)))) == expected

        verify()
        for (prop, _), value in zip(MASKS.values(), (0.0, 0.75, 0.25)):
            setattr(bone, prop + '_override', True)
            setattr(bone, prop, value)
        verify()
        bone.anders_upper_body_override = False
        verify()
        bone.anders_upper_body_override = True
        verify()
        for prop, _ in MASKS.values():
            setattr(bone, prop + '_override', False)
        verify()
    print('PASS', path.name)


try:
    paths = sys.argv[sys.argv.index('--') + 1:]
    if not paths:
        raise ValueError('Provide extracted stock UGX paths after --')
    print('Blender', bpy.app.version_string)
    for filename in paths:
        check(Path(filename).resolve())
finally:
    addon.unregister()
