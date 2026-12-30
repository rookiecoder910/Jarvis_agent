"""Export the desktop renderer's touch and speech poses into Android atlases."""
import sys, shutil, math
from pathlib import Path
from PIL import Image
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
from ultron_gaze import Gaze
out=base/'art'
out.mkdir(exist_ok=True)
for name in ('Luna.webp','Activities.webp'):
    shutil.copyfile(base.parent/'assets/pet3d'/name,out/name)
g=Gaze()
sheet=Image.new('RGBA',(140*8,140*15))
for i in range(120):
    t=i/24
    if i==48:
        g.pat.start,g.pat.until=t,t+1.86
    g.pat.update(t,0,0)
    g.track(t,0,0)
    if i>=96:
        g.head=(0,0)
        g.volume=(i-96)%8/7
        g.speaking_until=float('inf')
    im=g.seated(t)
    sheet.paste(im,(140*(i%8),140*(i//8)))
    if i==0:
        im.save(base/'src/main/res/drawable/luna.png')
sheet.save(out/'Touch.webp',lossless=True)
sheet=Image.new('RGBA',(140*8,140*5))
for i in range(40):
    g.head=g.eye=((i%8)/3.5-1,(i//8)/2-1)
    g.speaking_until=0
    sheet.paste(g.seated(0),(140*(i%8),140*(i//8)))
sheet.save(out/'Look.webp',lossless=True)
