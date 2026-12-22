"""Render an exact axial section and the midpoint error of the synthetic sweep."""
from pathlib import Path
from math import sqrt
from phantom import SHELL, TARGET, INSERT, direction, measure, point, sweep


def figure():
    navy, teal, amber, slate = "#122E46", "#007E78", "#B45022", "#496477"
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 482" width="1100" height="482" role="img">',
                '<title>PCM3D • synthetic geometry and sampling accuracy</title>',
                '<desc>Axial section through an ellipsoidal target with twelve rays. The 210 degree ray crosses the insert. Errors are compared with the sampling interval for three elevations.</desc>',
                '<rect width="1100" height="482" fill="#F7FAFC" rx="12"/>',
                '<g font-family="DejaVu Sans,Arial,sans-serif">']

    def label(x, y, text, size=16, color=slate, weight=400, anchor="start"):
        elements.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    def line(x, y, x2, y2, color, width=1):
        elements.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    def circle(x, y, r, color):
        elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def xy(p):
        return (250 + scale*p[0], 247 - scale*p[1])

    scale = 3.85
    label(34, 37, "01   /   AXIAL SECTION", 15, teal, 700)
    label(34, 64, "Entry to first target contact", 23, navy, 700)
    line(490, 32, 490, 450, "#D4E1E9")
    for shape, fill, edge in ((SHELL, "#E9F1F6", "#86A6BA"), (INSERT, "#FCDFCA", amber), (TARGET, "#9DDDD5", teal)):
        x, y = xy(shape.center)
        factor = scale*sqrt(1-((TARGET.center[2]-shape.center[2])/shape.radii[2])**2)
        elements.append(f'<ellipse cx="{x}" cy="{y}" rx="{factor*shape.radii[0]}" ry="{factor*shape.radii[1]}" fill="{fill}" stroke="{edge}" stroke-width="1.6"/>')
    for theta in range(0, 360, 30):
        u = direction(theta, 0)
        lo, hi, length = measure(u)
        a, b = (xy(point(TARGET.center, u, t)) for t in [lo, hi])
        line(*a, *b, navy if length else "#7191A5", 3 if length else 1.6)
        circle(*b, 4, navy)
        if length:
            p, q = INSERT.interval(TARGET.center, u)
            line(*xy(point(TARGET.center, u, p)), *xy(point(TARGET.center, u, q)), amber, 6)
            label(b[0]-12, b[1]+16, f"{theta}°", 15, navy, 700, "end")
    circle(*xy(TARGET.center), 4, teal)
    for x, name, color in [(49, "Target", teal), (170, "Insert", amber), (282, "Shell entry", navy)]:
        circle(x, 448, 5, color)
        label(x+13, 453, name, 16, navy)

    label(530, 37, "02   /   NUMERICAL CHECK", 15, teal, 700)
    label(530, 64, "Insert length at 210°", 23, navy, 700)
    label(530, 101, "The same bearing crosses the insert at all three elevations.")
    label(530, 126, "Points show the absolute error of midpoint sampling.")
    rows = [r for r in sweep() if r["bearing_deg"] == 210]
    left, right = 803, 1042
    for x, s in [(530, "Elevation"), (653, "Exact length"), (left, "Absolute error (mm)")]:
        label(x, 180, s, 15, navy, 700)
    for tick in range(6):
        x = left+(right-left)*tick/5
        line(x, 201, x, 356, "#CBDCE6")
        label(x, 380, f"{tick/20:.2f}", 13, slate, 400, "middle")
    for i, row in enumerate(rows):
        y = 222+i*56
        label(530, y+5, f"{row['elevation_deg']:+d}°".replace("+0", "0"), 17, navy)
        label(653, y+5, f"{row['insert_mm']:.2f} mm", 17, navy)
        x = left+(right-left)*row["error_mm"]/0.25
        line(left, y, x, y, teal, 4)
        circle(x, y, 6, teal)
    line(530, 409, 1052, 409, "#D4E1E9")
    label(530, 449, "36 synthetic rays    /    0.25 mm maximum sampling step", 16, navy, 700)
    return "\n".join(elements+["</g></svg>", ""])


if __name__ == "__main__":
    Path(__file__).with_name("geometry.svg").write_text(figure(), encoding="utf-8")
