"""Pack the 120 transparent Blender frames for the desktop overlay."""
from pathlib import Path
from PIL import Image

folder = Path(__file__).parent
size = 140
atlas = Image.new('RGBA',(8*size,15*size))
for i in range(120):
    with Image.open(folder/f'pose_{i+1:04}.png') as pose:
        bounds = pose.getbbox()
        if min(bounds[:2])==0 or max(bounds[2:])>=240:
            print("Check framing",i+1,bounds)
    atlas.paste(pose.resize((size,size), Image.Resampling.LANCZOS),
                    (size*(i%8),size*(i//8)))
atlas.save(folder/'Luna.next.webp',lossless=True)
(folder/'Luna.next.webp').replace(folder/'Luna.webp')
