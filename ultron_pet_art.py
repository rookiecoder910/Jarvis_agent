"""Runtime sprite atlas and cartoon effects."""
from math import sin, cos, pi
from pathlib import Path
from PIL import Image, ImageDraw


def sprites():
    assets = Path(__file__).parent / "assets"
    atlas = assets / "pet3d/Luna.webp"
    if atlas.exists():
        with Image.open(atlas) as sheet:
            size = sheet.width // 8
            return [sheet.crop((x,y,x+size,y+size))
                    for y in range(0,sheet.height,size) for x in range(0,sheet.width,size)]
    with Image.open(assets / "ultron_pet.png") as sheet:
        w, h = sheet.width // 2, sheet.height // 2
        return [sheet.crop((x, y, x+w, y+h)).resize((120,120), Image.Resampling.LANCZOS)
                for y in (0,h) for x in (0,w)]


def pose_index(state, t):
    if state == "fall":
        return 64 + min(23, int(t*24))
    start, count, fps = {
        "idle": (0,48,24), "sleep": (48,16,8),
        "dizzy": (88,16,20), "pout": (104,16,12),
    }[state]
    return start + int(t*fps) % count


def frame(poses, state, t, gaze=None):
    im = Image.new("RGBA", (152,152))
    if state=="idle" and gaze is not None:
        pose = gaze.seated(t)
    elif len(poses)==120:
        pose = poses[pose_index(state,t)]
    elif len(poses)==56:
        index = {"idle":int(t*6)%16, "sleep":16+int(t*3)%8,
                 "fall":24+min(15,int(t*16)), "dizzy":40+int(t*10)%8,
                 "pout":48+int(t*5)%8}[state]
        pose = poses[index]
    else:
        pose = poses[{"idle":0,"sleep":1,"fall":2,"dizzy":2,"pout":3}[state]]
    y = 148 - pose.height
    if len(poses)==4:
        y += round(2*sin(t*3))
    if state == "fall" and len(poses)==4:
        pose = pose.rotate(-360*t, Image.Resampling.BICUBIC, expand=True)
    if state == "dizzy":
        y -= int(12*abs(sin(t*12))*max(0,1-t*2))
    im.alpha_composite(pose, ((152-pose.width)//2, y if len(poses)>4 else y+(120-pose.height)//2))
    d = ImageDraw.Draw(im)
    if state == "dizzy":
        for i in range(4):
            a = t*5+i*pi/2
            x,y = 76+54*cos(a), 24+11*sin(a)
            d.polygon([(x+sin(j*pi/5)*(4 if j%2 else 10),y-cos(j*pi/5)*(4 if j%2 else 10))
                       for j in range(10)], "#ffe653", "#80411c", 1)
    if state == "sleep":
        for i in range(3):
            d.text((114+i*10,26-i*9-int(3*sin(t*2+i))), "z", fill="#e1efff",
                   stroke_width=1, stroke_fill="#352746", font_size=12+i*2)
    # Windows color-key transparency needs a hard alpha edge.
    im.putalpha(im.getchannel("A").point(lambda a: 255 if a>=115 else 0))
    return im
