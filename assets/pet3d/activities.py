"""Build reaction loops in a separate Blender file from Luna.blend."""
import bpy as b
from math import sin,cos,pi
from pathlib import Path
from mathutils import Vector
sc=b.context.scene
base=Path(b.data.filepath)
assert base.name in ('Luna.blend','Activities.blend')
sc.frame_set(1)
objs=sc.objects
root,head=objs['Tumble'],objs['Nod']
arms=[objs['Sleeve'],objs['Sleeve.002']]
legs=[objs['Foot swing'],objs['Foot swing.001']]
ears=[o for o in head.children if o.name.startswith(('Velvet ear','Ear fluff'))]
for o in list(objs):
    if o.get('reaction_prop'):
        b.data.objects.remove(o,do_unlink=True)
    else:
        o.animation_data_clear()
        if o.type=='CURVE': o.data.animation_data_clear()
sc.camera.data.animation_data_clear()
sc.camera.data.ortho_scale=5.06
sc.timeline_markers.clear()
sc.frame_end=144
sc.render.fps=16
sc.cycles.samples=5
sc.render.resolution_x=sc.render.resolution_y=208
folder=base.parents[2]/'tmp'/'reactions'
folder.mkdir(exist_ok=True,parents=True)
sc.render.filepath=str(folder/'frame_')
def material(name,color):
    m=b.data.materials.get(name) or b.data.materials.new(name)
    m.use_nodes=True
    shader=m.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=(*color,1)
    shader.inputs['Emission Color'].default_value=(*color,1)
    shader.inputs['Emission Strength'].default_value=.35
    return m
metal=material('Berry aluminium',(.21,.11,.29))
edge=material('Lilac edge',(.64,.42,.92))
bright=material('Mint glass',(.23,.94,1))
gold=material('Gold trim',(1,.53,.1))
props=[]
def prop(o,parent,pos,mat=None):
    o['reaction_prop']=True
    o.parent=parent
    o.location=pos
    if mat:
        o.data.materials.append(mat)
    return o
def group(name):
    o=b.data.objects.new(name,None)
    sc.collection.objects.link(o)
    props.append(o)
    return prop(o,root,(0,0,0))
def box(parent,pos,size,mat,bevel):
    b.ops.mesh.primitive_cube_add(size=1)
    o=prop(b.context.object,parent,pos,mat)
    for v in o.data.vertices:
        for i in range(3): v.co[i]*=size[i]
    mod=o.modifiers.new('Rounded corners','BEVEL')
    mod.width=bevel
    mod.segments=4
    return o
laptop=group('Mini workstation')
box(laptop,(0,-.97,-1.24),(1.72,.81,.11),edge,.045)
box(laptop,(0,-1.34,-.86),(1.73,.13,.91),metal,.065).rotation_euler.x=.12
for s in [-1,1]:
    box(laptop,(s*.23,-1.435,-.85),(.09,.042,.3),bright,.019).rotation_euler.y=-s*.7
    box(laptop,(s*.23,-1.435,-1.04),(.09,.042,.3),bright,.019).rotation_euler.y=s*.7
box(laptop,(0,-1.46,-.94),(.07,.05,.41),edge,.02).rotation_euler.y=.28
lens=group('Search lens')
for radius,thickness,mat in [(.515,.073,gold),(.438,.021,bright)]:
    b.ops.mesh.primitive_torus_add(major_radius=radius,minor_radius=thickness,major_segments=48,minor_segments=10)
    prop(b.context.object,lens,(0,0,0),mat).rotation_euler.x=pi/2
box(lens,(.51,0,-.76),(.19,.165,.93),metal,.075).rotation_euler.y=-.62
box(lens,(-.23,-.02,.245),(.048,.04,.24),bright,.019).rotation_euler.y=.81
def key(o,attr,value,f):
    setattr(o,attr,value)
    o.keyframe_insert(attr,frame=f)
modes=['listening','thinking','coding','searching','processing','celebrating','confused','battery','music']
for idx,mode in enumerate(modes):
    sc.timeline_markers.new(mode,frame=1+idx*16)
    for k in range(16):
        f=idx*16+k+1
        a=k*pi/8
        music=mode=='music'
        yay=mode=='celebrating'
        listen=mode=='listening'
        code=mode=='coding'
        search=mode=='searching'
        sleepy=mode=='battery'
        confused=mode=='confused'
        think=mode=='thinking'
        processing=mode=='processing'
        bounce=(.29 if yay else .135 if music else 0)*sin(a)**2
        key(root,'location',(.095*sin(a) if music else 0,0,.55+bounce),f)
        key(root,'rotation_euler',(0,.085*sin(a) if music else 0,0),f)
        pitch=(.18 if listen else .22 if sleepy else .13 if code or processing else -.075 if think else 0)
        tilt=(.23 if think else -.31 if sleepy else -.16 if listen else 0)
        tilt+=(.22 if confused or music else .055)*sin(a)
        key(head,'rotation_euler',(pitch+(.095 if music or code else .035)*cos(2*a),tilt,
                                  .17*sin(a) if search or confused else .045*cos(a)),f)
        key(head,'location',(0,-.19 if listen else 0,.62+(.06 if listen else 0)),f)
        for ear in ears:
            side=-1 if ear.location.x<0 or (ear.type=='CURVE' and ear.data.splines[0].bezier_points[0].co.x<0) else 1
            if ear.type=='MESH':
                key(ear,'rotation_euler',(0,side*(.44-(.26+.06*sin(2*a) if listen else 0)),0),f)
                key(ear,'location',(side*(.815 if listen else .86),ear.location.y,1.13 if listen else 1.02),f)
            else:
                key(ear,'location',(-side*.045 if listen else 0,0,.1 if listen else 0),f)
        for arm,leg,s in zip(arms,legs,[-1,1]):
            angle=0
            if yay: angle=-s*(2.52+.26*sin(2*a))
            if music: angle=-s*(1.12+.46*s*sin(a))
            if confused: angle=-s*1.96
            if listen and s<0: angle=2.35
            if think and s>0: angle=.88
            if search and s>0: angle=-1.99
            key(arm,'rotation_euler',(-.48 if think and s>0 else -.12 if code else 0,angle,0),f)
            key(arm,'location',(s*.45,-.48 if search and s>0 else -.21 if code else 0,
                                -.55+(.32+.115*s*sin(3*a) if code else .08*cos(a) if confused else 0)),f)
            key(leg,'rotation_euler',(.26+(.64 if music or yay else .15)*s*sin(2*a),-.14*s,0),f)
        for name,visible in [('Bright eyes',not (sleepy or yay or k==13)),('Sleeping',sleepy or yay or k==13),
                             ('Smile',not (sleepy or confused or think)),('Frown',False),('Surprise',confused or think)]:
            key(objs[name],'scale',(1 if visible else .0001,)*3,f)
        for o,visible in zip(props,[code,search]):
            key(o,'scale',(1 if visible else .0001,)*3,f)
        key(laptop,'location',(0,0,-.27),f)
        key(lens,'location',(.52+.13*sin(a),-1.34,.31+.06*cos(a)),f)
sc.frame_set(1)
b.context.preferences.filepaths.save_version=0
b.ops.wm.save_as_mainfile(filepath=str(base.with_name('Activities.blend')))


