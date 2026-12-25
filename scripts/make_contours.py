"""Draw the demo's topographic background (random smooth terrain, traced as contours)."""
import pathlib
import contourpy
import numpy as np

rng = np.random.default_rng(4)
y, x = np.mgrid[0:90, 0:140]
z = sum(a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)) for a, cx, cy, s in
        zip(rng.uniform(-1, 1.5, 26), rng.uniform(0, 140, 26), rng.uniform(0, 90, 26), rng.uniform(9, 26, 26)))
gen = contourpy.contour_generator(x * 10, y * 10, z)
paths = []
for i, level in enumerate(np.linspace(z.min(), z.max(), 20)[1:-1]):
    d = "".join("M" + "L".join(f"{a:.0f} {b:.0f}" for a, b in line[::2]) for line in gen.lines(level))
    paths.append(f'<path d="{d}" stroke-width="{2 if i % 5 == 0 else 1}"/>')
out = pathlib.Path(__file__).resolve().parent.parent / "demo" / "contours.svg"
out.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1390 890" fill="none" stroke="#000">'
               + "".join(paths) + "</svg>\n")
print(out.stat().st_size, "bytes")
