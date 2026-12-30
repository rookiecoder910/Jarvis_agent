"""Pack the seven mouth openings rendered by talk.py."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

folder = Path(__file__).resolve().parent
sheet = Image.new('RGBA',(24*7,22))
mask = Image.new('L',(24,22))
ImageDraw.Draw(mask).rounded_rectangle((1,1,22,20),radius=7,fill=255)
mask = mask.filter(ImageFilter.GaussianBlur(1.15))
for i in range(7):
    with Image.open(folder.parents[1]/'tmp'/'gaze'/f'mouth_{39+i:04}.png') as layer:
        mouth = layer.crop((108,104,132,126))
        mouth.putalpha(mask)
        sheet.paste(mouth,(i*24,0))
sheet.save(folder/'Mouth.png')
