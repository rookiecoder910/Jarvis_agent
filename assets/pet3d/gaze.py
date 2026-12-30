"""Run on Luna.blend to render independent gaze layers with the original lighting."""
import bpy
from pathlib import Path
from math import sin, pi
scene = bpy.context.scene
base = Path(bpy.data.filepath)
assert base.name == 'Luna.blend'
folder = base.parents[2]/'tmp'/'gaze'
folder.mkdir(exist_ok=True, parents=True)
objects = scene.objects
head = objects['Nod']
scene.frame_set(1)
# Keep the rear curtain of hair behind the sweater.
head_parts = set(head.children_recursive) - {objects['Hair cascade']}
for obj in head_parts:
    # The desktop renderer places a view-dependent reflection over each lens.
    if obj.name.startswith('Lens glint'):
        obj.hide_render = True
    if obj.type=='CURVE':
        obj.data.animation_data_clear()
iris_names = {'Limbal ring','Violet','Glowing iris','Pupil','Iris rays','Catchlight','Pinpoint','Lower iris'}
irises = {o for o in head_parts if o.name.split('.')[0] in iris_names}
assert len(irises)==28, len(irises)
for o in [head, objects['Bright eyes'],objects['Sleeping']]:
    o.animation_data_clear()
for name in ('Frown','Smile','Surprise','Tumble'):
    objects[name].animation_data_clear()
scene.camera.data.animation_data_clear()
scene.render.filepath = str(folder/'layer_')
scene.frame_end = 95
# Body: one 24-frame kick cycle, followed by 35 awake and 35 closed-eye views.
for frame in range(1,96):
    x = ((frame-25)%7-3)/3
    y = (((frame-25)//7)%5-2)/2
    head.rotation_euler=(.142*y, .034*x, .20*x) if 25<=frame<95 else (0,0,0)
    head.keyframe_insert('rotation_euler',frame=frame)
    if frame in (1,25,60,95):
        for name,show in [('Sleeping',frame==60),('Bright eyes',frame!=60)]:
            obj=objects[name]
            obj.scale=(1 if show else .0001,)*3
            obj.keyframe_insert('scale',frame=frame)
        for obj in objects:
            if obj.type not in {'MESH','CURVE'}: continue
            obj.visible_camera = (obj not in head_parts if frame==1 else
                                  obj in irises if frame==95 else obj in head_parts and obj not in irises)
            obj.keyframe_insert('visible_camera',frame=frame)
for name in ('Bright eyes','Sleeping'):
    for fc in objects[name].animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
        for k in fc.keyframe_points:
            k.interpolation='CONSTANT'
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'Gaze.blend'))

