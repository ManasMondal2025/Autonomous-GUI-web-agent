"""Regenerate the Venus extension icons with Pillow (development only)."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter


OUT = Path(__file__).parent
SIZE = 512

base = Image.new("RGBA", (SIZE, SIZE))
pixels = base.load()
for y in range(SIZE):
    for x in range(SIZE):
        t = (x + y) / (2 * SIZE)
        pixels[x, y] = (
            int(189 - 96 * t),
            int(161 - 88 * t),
            int(255 - 50 * t),
            255,
        )

mask = Image.new("L", (SIZE, SIZE))
draw = ImageDraw.Draw(mask)
draw.rounded_rectangle((16, 16, SIZE - 17, SIZE - 17), radius=122, fill=255)
base.putalpha(mask)

art = Image.new("RGBA", (SIZE, SIZE))
glow = Image.new("RGBA", (SIZE, SIZE))
g = ImageDraw.Draw(glow)
g.ellipse((130, 95, 390, 355), fill=(230, 214, 255, 95))
glow = glow.filter(ImageFilter.GaussianBlur(64))
art.alpha_composite(glow)
art.alpha_composite(base)

d = ImageDraw.Draw(art)
d.rounded_rectangle((17, 17, SIZE - 18, SIZE - 18), radius=122,
                    outline=(246, 231, 255, 95), width=11)
d.arc((93, 70, 420, 397), start=210, end=330, fill=(218, 202, 255, 105), width=11)
d.line([(112, 116), (256, 403), (400, 116)], fill=(37, 25, 85, 66), width=65, joint="curve")
d.line([(112, 104), (256, 391), (400, 104)], fill=(255, 255, 255, 245), width=55, joint="curve")
d.ellipse((228, 65, 284, 121), fill=(255, 255, 255, 255))

for size in (16, 32, 48, 128):
    art.resize((size, size), Image.Resampling.LANCZOS).save(OUT / f"icon{size}.png")
