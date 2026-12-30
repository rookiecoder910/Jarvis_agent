"""Render jaw openings on the Gaze.blend front view, frames 39 to 45."""
from pathlib import Path
import bpy
base=Path(bpy.data.filepath)
assert base.name=='Gaze.blend'
sc=bpy.context.scene
sc.frame_set(42)
obj=sc.objects
obj['Nod'].animation_data_clear()
lip=obj['Lip']
for i in range(7):
    a=i/6
    f=39+i
    width=.114+.031*a
    opening=.006+.136*a
    for name,loc,scale in [
        ('Smile.001',(0,-.933,-.435-.045*a),(width,.037,opening)),
        ('Tongue',(0,-.974,-.435-.112*a),(.106*a,.012*a,.052*a))]:
        o=obj[name]
        o.location=loc
        o.scale=scale
        for key in ('location','scale'):
            o.keyframe_insert(key,frame=f)
    for j,p in enumerate(lip.data.splines[0].bezier_points):
        p.co=((j-1)*width,-.979,-.435+(.066*a if j!=1 else -.012+.046*a))
        p.keyframe_insert('co',frame=f)
sc.render.filepath=str(base.parent/'mouth_')
bpy.ops.wm.save_as_mainfile(filepath=str(base.parent/'Talk.blend'))
