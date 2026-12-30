"""Create a happy closed-eye variant of Gaze.blend. Render frames 60 through 94."""
import bpy
from pathlib import Path

base = Path(bpy.data.filepath)
assert base.name == 'Gaze.blend'
scene = bpy.context.scene
scene.frame_set(77)
for o in scene.objects:
    if o.name.startswith('Dreaming'):
        for p,z in zip(o.data.splines[0].bezier_points,(-.18,-.044,-.18)):
            p.co.z = z
        o.data.bevel_depth = .038
    elif o.name.startswith('Cheek'):
        o.scale = (.218,.071,.114)
        o.location.z = -.421
        o.location.y = -.87
        m = o.active_material.copy()
        shader = m.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = (1,.084,.17,1)
        shader.inputs['Emission Color'].default_value = (1,.06,.12,1)
        o.active_material = m
scene.objects['Smile.001'].scale = (.176,.045,.131)
scene.objects['Tongue'].scale = (.12,.018,.061)
scene.objects['Tongue'].location = (0,-.975,-.53)
for p in scene.objects['Lip'].data.splines[0].bezier_points:
    p.co.x *= 1.48
    p.co.z += .041 if abs(p.co.x)>.01 else -.008
scene.objects['Lip'].data.bevel_depth = .021
scene.render.filepath = str(base.parent/'pat_')
bpy.ops.wm.save_as_mainfile(filepath=str(base.parent/'Pat.blend'))
