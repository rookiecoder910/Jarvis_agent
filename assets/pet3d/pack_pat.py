"""Pack the 35 head-pat angles from Pat.blend."""
from pathlib import Path
from PIL import Image

folder = Path(__file__).resolve().parent
sheet = Image.new('RGBA',(7*240,5*240))
for i in range(35):
    with Image.open(folder.parents[1]/'tmp'/'gaze'/f'pat_{i+60:04}.png') as layer:
        assert layer.size == (240,240) and layer.getbbox()
        sheet.paste(layer,(i%7*240,i//7*240))
sheet.save(folder/'Pat.webp',lossless=True)
