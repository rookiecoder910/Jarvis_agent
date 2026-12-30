"""Bake screen-space motion derivatives from Gaze.blend's evaluated head mesh."""
import bpy
import numpy as np
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree
from pathlib import Path

scene = bpy.context.scene
scene.frame_set(42)
head = scene.objects['Nod']
deps = bpy.context.evaluated_depsgraph_get()
verts, faces, hair, ears = [], [], [], []
locks = {'Loose wave','Side gloss','Wavy locks','Curl','Face framing wave',
         'Rosewood ribbon','Wisps','Hair threads','Baby hair'}
for obj in head.children_recursive:
    if obj.hide_render or not obj.visible_camera or obj.type not in {'CURVE','MESH'}:
        continue
    evaluated = obj.evaluated_get(deps)
    mesh = evaluated.to_mesh()
    matrix = head.matrix_world.inverted() @ evaluated.matrix_world
    start = len(verts)
    verts.extend(matrix @ v.co for v in mesh.vertices)
    faces.extend(tuple(start+i for i in p.vertices) for p in mesh.polygons)
    hair.extend([obj.name.split('.')[0] in locks]*len(mesh.polygons))
    ears.extend([obj.name.split('.')[0] in {'Velvet ear','Ear fluff'}]*len(mesh.polygons))
    evaluated.to_mesh_clear()

tree = BVHTree.FromPolygons(verts,faces)
cam = scene.camera
view = cam.matrix_world.to_3x3()
project = view.transposed() * (240/cam.data.ortho_scale)
origin = cam.matrix_world.translation - head.matrix_world.translation
def rotation(x,y):
    return Euler((.142*y,.034*x,.20*x),'XYZ').to_matrix()

size = 64
fields = np.full((35,size,size,10),np.nan,dtype=np.float32)
for i in range(35):
    x,y = (i%7-3)/3,(i//7-2)/2
    rot = rotation(x,y)
    inv = rot.transposed()
    ray = inv @ view @ Vector((0,0,-1))
    nod = project @ ((rotation(x,y+.01)-rotation(x,y-.01))*50)
    turn = project @ ((rotation(x+.01,y)-rotation(x-.01,y))*50)
    for r in range(size):
        for c in range(size):
            offset = Vector(((c+.5)/size-.5,.5-(r+.5)/size,0))*cam.data.ortho_scale
            p,_,face,_ = tree.ray_cast(inv @ (origin + view @ offset),ray)
            if p is None:
                continue
            u,v = turn @ p,nod @ p
            weight = min(1,max(0,(.35-p.z)/2.45))**1.6 if hair[face] else 0
            # Deflect the free ends sideways and lift the outer curls a little.
            tip = project @ rot @ Vector((.16*weight,0,.036*p.x*weight))
            # Pivot the outer shell, pink lining and fluff together about the base.
            side = -1 if p.x < 0 else 1
            delta = Vector((0,0,0))
            if ears[face]:
                hinge = Vector((side*.77,0,.84))
                flick = Euler((.095,.245*side,0),'XYZ').to_matrix()
                delta = project @ rot @ (flick @ (p-hinge) - (p-hinge))
            fields[i,r,c,:6] = u.x,-u.y,v.x,-v.y,tip.x,-tip.y
            fields[i,r,c,6:] = 0
            start = 6 if side<0 else 8
            fields[i,r,c,start:start+2] = delta.x,-delta.y
np.save(Path(bpy.data.filepath).parent/'motion.npy',fields)
print(len(verts),len(faces),np.isfinite(fields).mean())
