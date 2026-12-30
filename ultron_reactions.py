"""Desktop activity playback. Task events contain only state, presenter and step counts."""
import asyncio
from math import sin,cos,pi
from pathlib import Path
import threading
import time
from PIL import Image,ImageDraw,ImageFont

MODES=('listening','thinking','coding','searching','processing','celebrating','confused','battery','music')
SPEED=(12,9,15,12,10,16,11,7,15)


def ambient(battery,playing):
    if battery and not battery.power_plugged and battery.percent<=20:
        return 'battery'
    return 'music' if playing else 'idle'


async def music_playing():
    from ultron_app_context import sessions
    for player in await sessions():
        info=player.get_playback_info()
        if info.playback_status.name.lower()!='playing':
            continue
        kind=getattr(info,'playback_type',None)
        if getattr(kind,'name','').lower()=='music':
            return True
        if kind is None and any(s in player.source_app_user_model_id.lower() for s in
                                ('spotify','music','itunes','tidal','foobar','winamp')):
            return True
    return False


class Reactions:
    def __init__(self):
        self.mode=self.background='idle'
        self.since=0.
        self.result=None
        self.progress=(0,0)
        self.label='Ready'
        self.frames=[]
        file=Path(__file__).parent/'assets/pet3d/Activities.webp'
        if file.exists():
            with Image.open(file) as sheet:
                self.frames=[sheet.crop((x,y,x+144,y+144)) for y in range(0,sheet.height,144)
                             for x in range(0,sheet.width,144)]
        self.font=ImageFont.load_default(size=21)

    def monitor(self):
        import psutil
        while True:
            try:
                battery=psutil.sensors_battery()
            except Exception:
                battery=None
            try:
                playing=asyncio.run(asyncio.wait_for(music_playing(),2))
            except Exception:
                playing=False
            self.background=ambient(battery,playing)
            time.sleep(4)

    def start(self):
        threading.Thread(target=self.monitor,daemon=True,name='LunaMedia').start()

    def receive(self,event,now):
        mode=event['mode']
        self.progress=tuple(event['progress'])
        done,total=self.progress
        count=f' · {done}/{total} steps' if total else ''
        self.label='Ready' if mode=='idle' else f"{event['owner']} · {event['label']}{count}"
        if event.get('presenter')=='Luna' and event['owner']=='Ultron' and mode!='idle':
            self.label+=' · Luna replies'
        if mode in ('celebrating','confused'):
            # Give a fast search or app action time to be seen before its result.
            self.result=(mode,max(now,self.since+.55),now+12)
            return
        self.result=None
        if mode!=self.mode:
            self.since=now
        self.mode=mode

    def select(self,now,speaking=False):
        if self.result:
            outcome,when,expires=self.result
            if now>=when:
                self.mode='idle'
                if now>expires:
                    self.result=None
                elif not speaking:
                    self.mode=outcome
                    self.since=now
                    self.result=None
        if self.mode in ('celebrating','confused') and now-self.since>2:
            self.mode='idle'
        if speaking:
            return 'idle'
        return self.mode if self.mode!='idle' else self.background

    def draw(self,mode,now):
        idx=MODES.index(mode)
        t=now-self.since if mode==self.mode else now
        im=Image.new('RGBA',(152,152))
        im.alpha_composite(self.frames[16*idx+int(t*SPEED[idx])%16],(4,6))
        d=ImageDraw.Draw(im)
        ink='#39263f'
        if mode=='processing':
            d.rounded_rectangle((38,97,114,109),6,fill=ink,outline='#f0c1ec')
            done,total=self.progress
            if total>1:
                if done:
                    d.rounded_rectangle((41,100,41+70*min(1,done/total),106),3,fill='#78edda')
            else:
                x=41+round(24*(1+sin(t*5)))
                d.rounded_rectangle((x,100,x+22,106),3,fill='#78edda')
        elif mode=='celebrating':
            for j in range(12):
                a=j*pi/6+.3
                r=53+12*sin(6*t+j)
                x,y=76+r*cos(a),72+r*sin(a)
                d.polygon([(x,y-6),(x+2,y-2),(x+5,y),(x+2,y+1),(x,y+6),
                           (x-1,y+1),(x-5,y),(x-1,y-1)],['#ffcb52','#ff9ab9','#98fff3'][j%3],ink)
        elif mode=='confused':
            d.text((119,20+3*sin(t*6)),'?',font=self.font,fill='#ffdc6b',stroke_width=2,stroke_fill=ink)
        elif mode=='battery':
            d.rounded_rectangle((110,15,136,29),3,fill=ink,outline='#fff0ed',width=2)
            d.rectangle((136,19,139,24),fill='#fff0ed')
            d.rectangle((114,19,118,25),fill='#ff6868')
            d.text((22,28+3*sin(t*3)),'z',font=self.font,fill='#dfd3ff',stroke_width=1,stroke_fill=ink)
        elif mode=='music':
            for j,x in enumerate((18,122)):
                y=27+round(8*sin(t*6+j*3))
                col=('#ffb8e3','#81e8ff')[j]
                d.ellipse((x,y+12,x+9,y+19),fill=col,outline=ink)
                d.line([(x+8,y+15),(x+8,y),(x+14,y+4)],fill=col,width=3)
        elif mode=='thinking':
            for j in range(3):
                x,y=111+10*j,20+3*sin(5*t-j)
                d.ellipse((x,y,x+7,y+7),fill='#ffe7fa',outline=ink)
        elif mode=='listening':
            for j in range(2):
                r=round(5+(t*14+j*6)%12)
                d.arc((126-r,61-r,126+r,61+r),-60,60,fill='#76f5e1',width=2)
        im.putalpha(im.getchannel('A').point(lambda a:255 if a>=115 else 0))
        return im
