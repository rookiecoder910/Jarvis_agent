"""Pack output from gaze.py after rendering Gaze.blend frames 1 through 95."""
from pathlib import Path
from PIL import Image

folder = Path(__file__).resolve().parent
sheet = Image.new('RGBA',(10*240,10*240))
for i in range(95):
    with Image.open(folder.parents[1]/'tmp'/'gaze'/f'layer_{i+1:04}.png') as layer:
        assert layer.size == (240,240) and layer.getbbox()
        sheet.paste(layer, (i%10*240,i//10*240))
sheet.save(folder/'Gaze.webp',lossless=True)
