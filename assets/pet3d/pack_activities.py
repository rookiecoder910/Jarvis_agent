"""Pack nine cyclic 16-frame reactions."""
from pathlib import Path
from PIL import Image
folder=Path(__file__).resolve().parent
sheet=Image.new('RGBA',(12*144,12*144))
for i in range(144):
    with Image.open(folder.parents[1]/'tmp'/'reactions'/f'frame_{i+1:04}.png') as im:
        assert im.size==(208,208)
        bounds=im.getbbox()
        if min(bounds[:2])==0 or max(bounds[2:])>=208:print('Check framing',i+1,bounds)
        sheet.paste(im.resize((144,144),Image.Resampling.LANCZOS),(144*(i%12),144*(i//12)))
sheet.save(folder/'Activities.webp',lossless=True)
