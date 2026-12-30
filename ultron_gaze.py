"""Cursor-directed seated pose. The directional camera grid is in assets/pet3d/gaze.py."""
from math import exp, hypot, sin, cos, floor, pi
from collections import deque
import cv2
import numpy as np
from pathlib import Path
import time
from PIL import Image


class HeadPat:
    """A short stroke and reversal across the crown, without a mouse button."""
    def __init__(self):
        self.samples = deque()
        self.start = self.until = -1.
        self.amount = self.age = 0.

    def update(self,now,x,y):
        if ((x-76)/35)**2+((y-40)/23)**2 > 1:
            self.samples.clear()
        else:
            while self.samples and now-self.samples[0][0] > .95:
                self.samples.popleft()
            self.samples.append((now,x,y))
            if now-self.samples[0][0]>=.09:
                for axis,end in ((1,x),(2,y)):
                    values = [p[axis] for p in self.samples]
                    if max(values)-max(values[0],end)>=10 or min(values[0],end)-min(values)>=10:
                        if now>=self.until:
                            self.start = now
                        self.until = now+1.65
                        self.samples.clear()
                        self.samples.append((now,x,y))
                        break
        self.age = now-self.start
        a = max(0,min(1,self.age/.13,(self.until-now)/.32))
        self.amount = a*a*(3-2*a)

    def flicks(self,t):
        if not self.amount:
            return ear_flicks(t)
        return tuple(self.amount*(.38-.6*cos(2*pi*3.7*self.age+phase))
                     for phase in (0,.85))


def ear_flicks(t):
    """Occasional independent flicks, with a quick outward turn and soft rebound."""
    def pulse(dt):
        if 0 <= dt < .09:
            return .5-.5*cos(pi*dt/.09)
        if .09 <= dt < .26:
            return .4+.6*cos(pi*(dt-.09)/.17)
        if .26 <= dt < .42:
            return -.1-.1*cos(pi*(dt-.26)/.16)
        return 0.
    t %= 18.7
    return (pulse(t-1.05)+.68*pulse(t-8.31)+.9*pulse(t-14.8),
            .88*pulse(t-4.52)+.52*pulse(t-4.98)+pulse(t-8.2)+.74*pulse(t-17.1))


def project(x,y,z,hx,hy):
    """Project a local point using the same head rotation and camera as Blender."""
    pitch,roll,yaw = .142*hy,.034*hx,.20*hx
    y,z = y*cos(pitch)-z*sin(pitch),y*sin(pitch)+z*cos(pitch)
    x,z = x*cos(roll)+z*sin(roll),z*cos(roll)-x*sin(roll)
    x,y = x*cos(yaw)-y*sin(yaw),x*sin(yaw)+y*cos(yaw)
    return 120+49.79*x,120-49.79*((z+.62)*.9979+y*.06486)


class Gaze:
    def __init__(self):
        self.pat = HeadPat()
        self.speaking_until = 0.
        self.volume = 0.
        with Image.open(Path(__file__).parent/'assets/pet3d/Mouth.png') as sheet:
            self.mouths = [sheet.crop((i*24,0,i*24+24,22)) for i in range(7)]
        self.eye = self.head = (0.,0.)
        self.previous = None
        self.velocity = (0.,0.)
        self.sway = self.sway_speed = 0.
        with np.load(Path(__file__).parent/'assets/pet3d/motion.npz') as data:
            flow = data['flow'].astype(np.float32)/16
        self.motion = [tuple(np.ascontiguousarray(f[:,:,j:j+2]) for j in range(0,10,2))
                       for f in flow]
        self.lens_y,self.lens_x = np.mgrid[-20:21,-20:21].astype(np.float32)
        self.grid = np.indices((240,240),dtype=np.float32)[::-1].transpose(1,2,0).copy()
        with Image.open(Path(__file__).parent/'assets/pet3d/Gaze.webp') as sheet:
            self.layers = []
            for i in range(95):
                x,y = i%10*240,i//10*240
                self.layers.append(sheet.crop((x,y,x+240,y+240)))
        # Premultiply alpha so interpolating a strand never adds a dark fringe.
        self.views = [np.asarray(layer.convert('RGBa')) for layer in self.layers[24:94]]
        with Image.open(Path(__file__).parent/'assets/pet3d/Pat.webp') as sheet:
            for i in range(35):
                x,y = i%7*240,i//7*240
                self.views.append(np.asarray(sheet.crop((x,y,x+240,y+240)).convert('RGBa')))
        del self.layers[24:94]
        iris = self.layers[-1]
        self.pupils = [iris.crop((x-10,87,x+10,109)) for x in (99,141)]

    def speech_level(self,level):
        if level is None:
            self.speaking_until = self.volume = 0.
            return
        self.speaking_until = time.monotonic()+.22
        target = max(0,min(1,(level-.035)*1.4))**.65
        self.volume += (.78 if target>self.volume else .55)*(target-self.volume)

    def track(self, now, dx, dy):
        dt = .033 if self.previous is None else min(.1,max(0,now-self.previous))
        self.previous = now
        if self.pat.amount:
            # Lean into the pat instead of chasing the pointer with closed eyes.
            a = self.pat.amount
            dx *= 1-.85*a
            dy = dy*(1-a)+a*(38+24*sin(8*self.pat.age))
        distance = hypot(dx,dy)
        # A radial dead zone keeps the eyes calm when the pointer is over her nose.
        def follow(old, reach, delay):
            weight = 1-exp(-dt/delay)
            scale = max(0,distance-6)/max(1,distance)/max(reach,distance-6)
            return tuple(v+(delta*scale-v)*weight for v,delta in zip(old,(dx,dy)))
        self.eye = follow(self.eye,115,.056)
        # Critically damped pursuit starts and stops with continuous velocity.
        scale = max(0,distance-6)/max(1,distance)/max(330,distance-6)
        decay = exp(-10*dt)
        def spring(x,v,goal):
            offset = x-goal
            k = v+10*offset
            return goal+(offset+k*dt)*decay, (v-10*k*dt)*decay
        old = self.head
        self.head,self.velocity = zip(*(spring(x,v,d*scale)
            for x,v,d in zip(old,self.velocity,(dx,dy))))
        # Inertia pulls the ends opposite the turn, followed by a small rebound.
        self.sway_speed -= 9*(self.head[0]-old[0]) + 1.8*(self.head[1]-old[1])
        steps = max(1,int(dt*120)+1)
        h = dt/steps
        for _ in range(steps):
            self.sway_speed -= (72*self.sway+7*self.sway_speed)*h
            self.sway += h*self.sway_speed

    @property
    def moving(self):
        return self.pat.amount>0 or hypot(*self.velocity)>.04 or abs(self.sway)>.02 or abs(self.sway_speed)>.12

    def _head_image(self, blink, flicks):
        hx,hy = self.head
        u,v = hx*3+3,hy*2+2
        left,top = min(5,max(0,floor(u))),min(3,max(0,floor(v)))
        fx,fy = u-left,v-top
        result = None
        total = 0.
        for row,wy in ((top,1-fy),(top+1,fy)):
            for col,wx in ((left,1-fx),(left+1,fx)):
                weight = wx*wy
                if weight < .001:
                    continue
                i = row*7+col
                turn,nod,tip,ear_l,ear_r = self.motion[i]
                offset = turn*(hx-(col-3)/3)+nod*(hy-(row-2)/2)+tip*self.sway
                if flicks[0]:
                    offset += ear_l*flicks[0]
                if flicks[1]:
                    offset += ear_r*flicks[1]
                source = self.grid-cv2.resize(offset,(240,240))
                layer = self.views[i+35*blink]
                if self.pat.amount == 1:
                    layer = self.views[i+70]
                elif self.pat.amount:
                    a = self.pat.amount
                    layer = cv2.addWeighted(layer,1-a,self.views[i+70],a,0)
                view = cv2.remap(layer,source,None,cv2.INTER_LINEAR)
                total += weight
                result = view if result is None else cv2.addWeighted(
                    result,1-weight/total,view,weight/total,0)
        return Image.frombytes('RGBa',(240,240),result.tobytes()).convert('RGBA')

    def _reflections(self,pose):
        # A soft window reflection on convex glass slides against the head turn.
        hx,hy = self.head
        for side in (-1,1):
            cx,cy = project(side*.426,-1.11,-.105,hx,hy)
            x,y = round(cx),round(cy)
            u = (self.lens_x+(x-cx))/(17*cos(.20*hx))
            v = (self.lens_y+(y-cy))/(14*cos(.142*hy))
            mask = np.clip((1-u*u-v*v)*7,0,1)
            stripe = u+(.64+.12*hx)*v+.56+.52*hx+.28*hy+.04*side
            light = (198*np.exp(-35*stripe**2)+86*np.exp(-140*(stripe-.31)**2))
            # Keep the center translucent so the pupils stay readable.
            strength = np.clip(.52-.58*v,.22,1)
            alpha = (mask*light*strength).astype(np.uint8)
            reflection = Image.new('RGBA',(41,41),(235,247,255,0))
            reflection.putalpha(Image.fromarray(alpha))
            pose.alpha_composite(reflection,(x-20,y-20))

    def seated(self,t):
        ex,ey = self.eye
        hx,hy = self.head
        blink = self.pat.amount>.1 or int(t*24)%48 in (33,34)
        pose = self.layers[int(t*24)%24].copy()
        pose.alpha_composite(self._head_image(blink,self.pat.flicks(t)))
        if not blink:
            for side,iris in zip((-1,1),self.pupils):
                px,py = project(side*.414,-1.066,-.111,hx,hy)
                px += 3.9*ex
                py += 2.55*ey
                # Keep the pupil moving even across a fraction of a pixel.
                ix,iy = floor(px),floor(py)
                pupil = iris.transform((22,24),Image.Transform.AFFINE,
                   (1,0,ix-px-1,0,1,iy-py-1),Image.Resampling.BILINEAR)
                pose.alpha_composite(pupil,(ix-11,iy-12))
        self._reflections(pose)
        if time.monotonic()<self.speaking_until:
            cx,cy = project(0,-.95,-.46,hx,hy)
            mouth = self.mouths[round(6*self.volume)]
            pose.alpha_composite(mouth,(round(cx)-12,round(cy)-11))
        return pose.resize((140,140),Image.Resampling.LANCZOS)
