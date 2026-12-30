"""Luna: seated loop, sleep, tumble, landing and pout."""
import bpy as b
from math import sin,cos,pi
from mathutils import Vector
from pathlib import Path
out=Path('D:/Jarvis_agent/assets/pet3d')
sc=b.context.scene
assert not b.data.filepath or Path(b.data.filepath)==out/'Luna.blend'
b.ops.object.select_all(action='SELECT')
b.ops.object.delete()
sc.render.engine='CYCLES'
sc.cycles.samples=5
sc.cycles.max_bounces=3
sc.cycles.use_denoising=True
sc.render.film_transparent=True
sc.render.resolution_x=sc.render.resolution_y=240
sc.render.resolution_percentage=100
sc.render.fps=24
sc.frame_end=120
sc.world.color=(.45,.36,.43)
sc.world.use_nodes=False
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
def mat(name,c,rough=.42):
    m=b.data.materials.new(name)
    m.diffuse_color=(*c,1)
    m.roughness=rough
    m.use_nodes=True
    shader=m.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=(*c,1)
    shader.inputs['Roughness'].default_value=rough
    return m
hair=mat('Black cherry',(.048,.019,.044),.54)
lock=mat('Plum satin',(.094,.039,.075),.53)
skin=mat('Peach',(1,.66,.57))
pink=mat('Strawberry',(1,.31,.51))
blush=mat('Blush',(1,.24,.29))
cream=mat('Milk',(1,.84,.88))
ink=mat('Espresso',(.014,.005,.022),.26)
violet=mat('Amethyst',(.36,.045,.68),.2)
lilac=mat('Lilac',(.67,.38,1))
def pivot(name,pos,parent=None):
    o=b.data.objects.new(name,None)
    sc.collection.objects.link(o)
    o.parent=parent
    o.location=pos
    return o
root=pivot('Tumble',(0,0,.55))
head=pivot('Nod',(0,0,.62),root)
def ball(n,p,r,m,parent=head):
    b.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=20)
    o=b.context.object
    o.name=n
    o.parent=parent
    o.location=p
    o.scale=r
    o.data.materials.append(m)
    for poly in o.data.polygons: poly.use_smooth=True
    return o
def curve(n,pts,r,m,parent=head,loop=False):
    c=b.data.curves.new(n,'CURVE')
    c.dimensions='3D'
    c.bevel_depth=r
    c.bevel_resolution=4
    c.use_fill_caps=True
    s=c.splines.new('BEZIER')
    s.bezier_points.add(len(pts)-1)
    for p,v in zip(s.bezier_points,pts):
        p.co=v[:3]
        p.handle_left_type=p.handle_right_type='AUTO'
        if len(v)>3:p.radius=v[3]
    s.use_cyclic_u=loop
    o=b.data.objects.new(n,c)
    sc.collection.objects.link(o)
    o.parent=parent
    c.materials.append(m)
    return o
face=ball('Face',(0,-.18,-.04),(1.068,.83,.941),skin)
for v in face.data.vertices:
    v.co.x *= 1-.24*max(0,-v.co.z-.34)**1.3
def glow(material,amount):
    shader=material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Emission Color'].default_value=material.diffuse_color
    shader.inputs['Emission Strength'].default_value=amount
glow(skin,.42)
glow(violet,.7)
glow(lilac,.6)
glow(cream,.34)
berry=mat('Iris rim',(.072,.009,.128))
orchid=mat('Orchid',(.84,.12,.62))
glow(orchid,.7)
glow(blush,.32)
ball('Crown',(0,.12,.12),(1.16,.96,1.08),hair)
ball('Hair cascade',(0,.51,-.64),(1.13,.54,1.49),hair)
ball('Sweater',(0,0,-.81),(.62,.5,.72),pink,root)
ball('Hood',(0,.17,-.41),(.75,.58,.34),blush,root)
ball('Kitten emblem',(0,-.5,-.78),(.21,.04,.17),cream,root)
shine=mat('Rosewood sheen',(.34,.145,.235),.4)
candy=mat('Cherry piping',(.58,.046,.16))
snow=mat('Reflection',(1,.98,1))
snow.node_tree.nodes.get('Principled BSDF').inputs['Emission Color'].default_value=(1,.9,1,1)
snow.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=1.5
for side in (-1,1):
    ball('Kitten ear',(side*.135,-.51,-.65),(.063,.045,.09),cream,root).rotation_euler.y=-side*.39
    ball('Kitten eyes',(side*.083,-.55,-.77),(.023,.015,.03),ink,root)
    curve('Neck binding',[(0,-.537,-.49),(.22*side,-.50,-.445),(.39*side,-.38,-.36)],.045,cream,root)
    curve('Sweater fold',[(.12*side,-.51,-1.04,.1),(.3*side,-.46,-.98),(.42*side,-.38,-.88,.2)],.028,candy,root)
arms=[]
legs=[]
eyes=pivot('Bright eyes',(0,0,0),head)
shut=pivot('Sleeping',(0,0,0),head)
angry=pivot('Frown',(0,0,0),head)
smile=pivot('Smile',(0,0,0),head)
shock=pivot('Surprise',(0,0,0),head)
for s in (-1,1):
    def path(n,pts,r,m,parent=head):
        return curve(n,[(s*x,*v) for x,*v in pts],r,m,parent)
    for size,col,y in [(1,hair,.02),(.66,pink,-.165)]:
        b.ops.mesh.primitive_cone_add(vertices=48,radius1=.51*size,radius2=.045,depth=.91*size)
        o=b.context.object
        o.name='Velvet ear'
        o.parent=head
        o.location=(s*.86,y,1.02)
        o.rotation_euler.y=s*.44
        o.scale.y=.56
        o.data.materials.append(col)
        mod=o.modifiers.new('Soft tips','BEVEL')
        mod.width=.08
        mod.segments=4
    for j in range(3):
        path('Wavy locks',[(.67,.13+j*.19,.62),(.99+j*.05,.02+j*.2,-.33),
              (1.18+j*.04,.05+j*.19,-1.32),(.93,.12+j*.17,-2.03,.66),(.65,.03,-2.14,.04)],.235,hair if j!=1 else lock)
    path('Curl',[(.84,-.26,.42),(.99,-.44,-.36),(.78,-.51,-1.12,.65),(.98,-.58,-1.62,.08)],.15,lock)
    ball('Cheek',(s*.625,-.853,-.382),(.187,.067,.092),blush)
    for j in range(3):
        x=.54+.076*j
        path('Blush stroke',[(x,-.897,-.44),(x+.03,-.899,-.389)],.011,cream)
    for j in range(3):
        path('Ear fluff',[(.84,-.38,.895+j*.07,.7),(.96,-.36,.99+j*.065),(1.08,-.33,1.12+j*.04,.02)],.052,cream)
    path('Face framing wave',[(.72,-.53,.86,.3),(1,-.69,.33),(.948,-.72,-.45,.75),(.76,-.69,-.94,.48),(.91,-.69,-1.36,.04)],.17,hair)
    path('Rosewood ribbon',[(.96,-.841,.43,.1),(1.013,-.85,.12),(.97,-.846,-.43,.58),(.792,-.78,-.89,.03)],.027,shine)
    for j in range(2):
        path('Wisps',[(1.01,-.33,-.21,.2),(1.14+j*.11,-.26,-.94),(1.35+j*.12,-.19,-1.66,.68),(1.09+j*.17,-.29,-2.03,.03)],.072,lock)
        path('Hair threads',[(1.13+j*.12,-.34,-.94,.07),(1.36+j*.12,-.275,-1.63), (1.21+j*.16,-.33,-1.94,.08)],.016,shine)
    # Flared upper eyelids, graded violet irises and reflected light.
    ball('Almond',(s*.426,-.951,-.112),(.25,.069,.19),cream,eyes).rotation_euler.y=-s*.13
    ball('Limbal ring',(s*.414,-1.011,-.111),(.181,.052,.199),berry,eyes)
    ball('Violet',(s*.414,-1.038,-.133),(.155,.039,.166),violet,eyes)
    ball('Glowing iris',(s*.414,-1.066,-.207),(.121,.02,.084),orchid,eyes)
    ball('Pupil',(s*.414,-1.074,-.087),(.088,.023,.124),ink,eyes)
    for j in range(7):
        theta=(j-3)*.32
        ball('Iris rays',(s*.414+.126*sin(theta),-1.093,-.118-.145*cos(theta)),(.011,.007,.025),lilac,eyes).rotation_euler.y=-theta
    ball('Catchlight',(s*.414-.067,-1.101,-.047),(.058,.009,.058),snow,eyes)
    ball('Pinpoint',(s*.414+.069,-1.104,-.191),(.026,.007,.03),snow,eyes)
    path('Winged liner',[(.173,-1.095,-.11,.08),(.265,-1.098,.026,.84),(.46,-1.098,.083,1.17),(.636,-1.09,.045),(.736,-1.09,.132,.04)],.043,ink,eyes)
    path('Lower lid',[(.49,-1.065,-.29,.06),(.604,-1.058,-.235),(.681,-1.039,-.132,.15)],.013,lock,eyes)
    path('Lower iris',[(.31,-1.074,-.207,.25),(.411,-1.076,-.272),(.51,-1.073,-.204,.25)],.027,lilac,eyes)
    for j in range(2):
        path('Eyelash tips',[(.55,-1.07,.061-j*.05),(.665,-1.06,.115-j*.05),(.715,-1.05,.176-j*.075,.04)],.022,ink,eyes)
    path('Eyebrow',[(.225,-.986,.222,.22),(.412,-.96,.282),(.56,-.91,.245,.14)],.024,hair,eyes)
    path('Hinge',[(.776,-1.119,-.08),(.846,-1.11,-.06)],.036,pink)
    path('Dreaming',[(.23,-.99,-.12),(.42,-.99,-.2),(.61,-.94,-.12)],.031,ink,shut)
    path('Brow',[(.18,-1.085,.012),(.42,-1.09,.128),(.61,-1.075,.19,.2)],.052,ink,angry)
    curve('Round glasses',[(s*.426+.375*cos(a*pi/4),-1.11,-.105+.313*sin(a*pi/4)) for a in range(8)],.027,ink,loop=True)
    path('Temple',[(.8,-1.11,-.07),(1,-.57,.02),(1.01,0,.03)],.032,ink)
    curve('Lens glint',[(s*.426-.27,-1.153,-.031,.4),(s*.426-.14,-1.153,.123)],.021,snow)
    arm=pivot('Sleeve',(s*.45,0,-.55),root)
    arms.append(arm)
    curve('Sleeve',[(0,0,0),(.13*s,-.38,-.26),(-.18*s,-.63,-.55)],.241,pink,arm)
    ball('Cuff',(-.18*s,-.63,-.55),(.21,.18,.16),pink,arm)
    for k in range(3):
        ball('Fingertip',(-.18*s+(k-1)*.069,-.837,-.659),(.046,.06,.079),skin,arm)
        curve('Ribbed cuff',[(-.33*s,-.715,-.52+k*.042),(-.18*s,-.816,-.50+k*.042),(-.03*s,-.72,-.52+k*.042)],.019,cream,arm)
    ball('Paw',(-.18*s,-.73,-.62),(.15,.15,.14),skin,arm)
    leg=pivot('Foot swing',(.28*s,-.43,-1.24),root)
    legs.append(leg)
    ball('Knee',(0,.05,0),(.247,.36,.235),ink,leg)
    ball('Tights',(0,-.1,-.31),(.19,.2,.39),ink,leg)
    ball('Sneaker',(0,-.18,-.65),(.239,.34,.19),pink,leg)
    ball('Sole',(0,-.18,-.76),(.245,.35,.091),cream,leg)
    ball('Toe cap',(0,-.439,-.692),(.202,.117,.088),cream,leg)
    curve('Sneaker piping',[(-.218,-.29,-.735),(0,-.559,-.735),(.218,-.29,-.735)],.016,candy,leg)
    for z in [-.54,-.605]:
        ball('Lace',(0,-.486,z),(.126,.04,.025),cream,leg)
curve('Bridge',[(-.06,-1.11,-.07),(0,-1.13,-.04),(.06,-1.11,-.07)],.033,ink)
ball('Smile',(0,-.93,-.474),(.121,.038,.102),candy,smile)
ball('Tongue',(0,-.967,-.515),(.081,.012,.048),pink,smile)
curve('Lip',[(-.124,-.973,-.412),(0,-.973,-.432),(.124,-.973,-.412)],.015,ink,smile)
curve('Pout',[(-.14,-.92,-.49),(-.07,-.945,-.427),(0,-.95,-.46),(.07,-.945,-.427),(.14,-.92,-.49)],.038,ink,angry)
ball('Gasp',(0,-.925,-.46),(.103,.054,.117),ink,shock)
# Layered side-swept fringe, with tapered highlights following each lock.
# Fine tapered flyaways and soft, two-tone side locks.
for s in [-1,1]:
    for j in range(3):
        curve('Loose wave',[(s*.94,-.61,.41,.06),(s*(1.07+.046*j),-.625,-.28,.93),
             (s*(.95+.084*j),-.61,-.88,1),(s*(.91+.115*j),-.58,-1.41,.73),
             (s*(1.09+.106*j),-.54,-1.79,.04)],.063,lock if j==1 else hair)
    curve('Flyaway',[(s*.83,-.35,.84,.04),(s*1.12,-.49,.4),(s*1.37,-.49,.24,.01)],.028,hair)
    curve('Side gloss',[(s*1.13,-.72,-.03,.01),(s*1.095,-.69,-.5),(s*.996,-.687,-.91,.01)],.021,shine)
for j,(x,tip,z) in enumerate([(-.79,-1.02,.06),(-.5,-.83,.18),(-.19,-.58,.163),(.072,-.365,.125),(.47,.72,.22),(.76,1.06,.066)]):
    y=-.85-.125*(1-abs(x))
    curve('Silk fringe',[(.18+x*.24,-.29,1.09,.48),(x*.81+.09,-.711,.883,.97),(x,y,.594,.83),((x+tip)/2,y-.069,z+.11,.42),(tip,y-.088,z,.012)],.237,hair if j!=2 else lock)
    for q in [-1,1]:
        curve('Strand',[(x*.81+.09+q*.06,-.938,.947,.04),(x+q*.065,y-.207,.602),((x+tip)/2+q*.04,y-.179,z+.116,.49),(tip,y-.101,z,.01)],.013,shine if q==1 else ink)
    curve('Hair shine',[(x+.004,y-.218,.725,.02),(x-.042,y-.225,.621),(x-.11,y-.216,.517,.01)],.035,shine)
for k in [-1,1]:
    curve('Cross pin',[(-.98,-1.19,.415+k*.126),(-.698,-1.214,.415-k*.126)],.037,lilac)
    curve('Pink pin',[(.71,-1.21,.36+k*.056),(.999,-1.196,.424+k*.056)],.037,pink)
    ball('Pin ear',(.837+k*.09,-1.225,.682),(.049,.042,.078),ink)
    ball('Pin eye',(.837+k*.053,-1.287,.576),(.017,.02,.021),snow)
ball('Kitty barrette',(.837,-1.216,.581),(.144,.067,.116),ink)
curve('Blue pin',[(-.97,-1.18,.193),(-.711,-1.19,.203)],.033,lilac)
for j in range(4):
    curve('Baby hair',[(.24-j*.06,-1.01,.727,.07),(.093-j*.084,-1.18,.422),(-.171-j*.109,-1.136,.19+j*.03,.54),(-.36-j*.1,-1.06,.149+j*.03,.01)],.019,lock if j%2 else hair)
def aim(o,p):
    o.location=p
    o.rotation_euler=(Vector((0,0,.55))-Vector(p)).to_track_quat('-Z','Y').to_euler()
b.ops.object.camera_add()
cam=sc.camera=b.context.object
cam.data.type='ORTHO'
cam.data.ortho_scale=4.82
aim(cam,(0,-12,1.33))
for p,power,color in [((-4,-5,6),750,(1,.85,.86)),((4,-4,2),490,(.82,.86,1)),((3,3,5),1100,(1,.44,.67))]:
    b.ops.object.light_add(type='AREA')
    o=b.context.object
    aim(o,p)
    o.data.energy=power
    o.data.color=color
    o.data.size=4
# Keep the roots planted. Distal points lag the head and flare on rotation.
strands=[]
for o in head.children:
    if o.type=='CURVE' and o.name.split('.')[0] in {'Loose wave','Side gloss','Wavy locks','Curl','Face framing wave','Rosewood ribbon','Wisps','Hair threads','Baby hair'}:
        for point in o.data.splines[0].bezier_points:
            x,y,z=point.co
            weight=max(0,min(1,(.34-z)/2.45))**1.44
            if weight:
                left,right=point.handle_left.copy(),point.handle_right.copy()
                point.handle_left_type=point.handle_right_type='FREE'
                strands.append((point,x,y,z,weight,left,right))
for f in range(1,121):
    i=f-1
    sleep=48<=i<64
    fall=64<=i<88
    dizzy=88<=i<104
    pout=i>=104
    phase=(i-64)/23 if fall else 0
    a=i*pi/24 if i<48 else (i-48)*pi/8
    lift=sin(pi*phase)
    cam.data.ortho_scale=4.82+.49*lift*lift
    cam.data.keyframe_insert("ortho_scale",frame=f)
    def rotate(o,*v):
        o.rotation_euler=v
        o.keyframe_insert('rotation_euler',frame=f)
    rotate(root,.18*sin(phase*2*pi),2*pi*(phase-.065*sin(2*pi*phase)),.25*sin(phase*2*pi))
    rotate(head,.17+.035*cos(a) if sleep else .04*sin(a*2),
           -.31 if sleep else (.18*sin(a) if dizzy else .055*cos(a)-.2*lift),
           .26+.045*sin(a) if pout else .125*sin(a))
    for point,x,y,z,w,left,right in strands:
        side=1 if x>0 else -1
        wave=.10*sin(a-w*1.7+side*.32)
        if fall:
            wave=lift*(.63+.29*sin(phase*pi*3-w*2)+.28*side)
        elif dizzy:
            wave=.29*sin(a-w*1.65)
        elif sleep:
            wave*=.32
        offset=Vector((w*wave,w*.17*lift,w*(.63*lift+.24*wave*side)))
        point.co=Vector((x,y,z))+offset
        point.handle_left=left+offset
        point.handle_right=right+offset
        point.keyframe_insert('handle_left',frame=f)
        point.keyframe_insert('handle_right',frame=f)
        point.keyframe_insert('co',frame=f)
    for j,s in enumerate([-1,1]):
        rotate(arms[j],-.38*lift,-s*1.62*lift if fall else s*.65 if pout else .04*sin(a),s*.88*lift)
        swing=sin(2*a)*s
        flex=.38+.74*swing if i<48 else .12+.07*swing
        if fall: flex=.22+lift*(.78+s*.48*cos(4*pi*phase))
        rotate(legs[j],flex,-s*(.11+.23*lift+.15*swing),s*.12*swing)
    blink=i in (33,34)
    for group,show in [(eyes,not sleep and not dizzy and not blink),(shut,sleep or dizzy or blink),(smile,i<48),(angry,pout),(shock,fall or dizzy)]:
        group.scale=(1 if show else .0001,)*3
        group.keyframe_insert('scale',frame=f)
for f,n in [(1,'Sit'),(49,'Sleep'),(65,'Tumble'),(89,'Dizzy'),(105,'Pout')]:
    sc.timeline_markers.new(n,frame=f)
sc.frame_set(1)
sc.render.filepath=str(out/'pose_')
b.context.preferences.filepaths.save_version=0
b.ops.wm.save_as_mainfile(filepath=str(out/'Luna.blend'))





