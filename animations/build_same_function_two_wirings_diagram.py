"""Generate same-function-two-wirings.excalidraw: one hidden layer drawn in two neuron orders, same f(x)."""

import json
from pathlib import Path

elements: list[dict] = []
_seed = [2000]


def _base(kind: str, x: float, y: float, w: float, h: float, **kw) -> dict:
    _seed[0] += 1
    el = {
        "id": f"{kind}-{_seed[0]}", "type": kind, "x": x, "y": y, "width": w, "height": h, "angle": 0,
        "strokeColor": "#1e1e1e", "backgroundColor": "transparent", "fillStyle": "solid", "strokeWidth": 2,
        "strokeStyle": "solid", "roughness": 1, "opacity": 100, "groupIds": [], "roundness": {"type": 2},
        "seed": _seed[0] * 7919, "version": 1, "isDeleted": False, "boundElements": None, "updated": 1,
        "link": None, "locked": False,
    }
    el.update(kw)
    elements.append(el)
    return el


def text(s: str, x: float, y: float, size: int = 18, color: str = "#374151", center: bool = False) -> dict:
    w = len(s) * size * 0.5
    if center:
        x = x - w / 2
    return _base("text", x, y, w, size * 1.25, strokeColor=color, roundness=None, text=s, fontSize=size,
                 fontFamily=5, textAlign="left", verticalAlign="top", containerId=None, originalText=s,
                 autoResize=True, lineHeight=1.25)


def node(cx: float, cy: float, label: str, fill: str, stroke: str, r: float = 30) -> None:
    _base("ellipse", cx - r, cy - r, 2 * r, 2 * r, backgroundColor=fill, strokeColor=stroke, strokeWidth=3)
    text(label, cx, cy - 12, size=20, color="#1e1e1e", center=True)


def line(p0: tuple[float, float], p1: tuple[float, float], color: str, width: float = 2, opacity: int = 75) -> None:
    (x0, y0), (x1, y1) = p0, p1
    _base("line", x0, y0, abs(x1 - x0), abs(y1 - y0), points=[[0, 0], [x1 - x0, y1 - y0]], strokeColor=color,
          strokeWidth=width, opacity=opacity, roundness=None, startBinding=None, endBinding=None,
          startArrowhead=None, endArrowhead=None)


def arrow(p0: tuple[float, float], p1: tuple[float, float], color: str) -> None:
    (x0, y0), (x1, y1) = p0, p1
    _base("arrow", x0, y0, abs(x1 - x0), abs(y1 - y0), points=[[0, 0], [x1 - x0, y1 - y0]], strokeColor=color,
          strokeWidth=3, roundness=None, startBinding=None, endBinding=None,
          startArrowhead="arrow", endArrowhead="arrow")


# hidden neurons: (label, light fill, stroke/edge colour)
NEURONS = {
    "1": ("#ffc9c9", "#e03131"),  # red
    "2": ("#b2f2bb", "#2f9e44"),  # green
    "3": ("#a5d8ff", "#1971c2"),  # blue
    "4": ("#ffec99", "#f08c00"),  # yellow
}
IN_Y, HID_Y, OUT_Y = (290, 390, 490), (240, 340, 440, 540), (340, 440)
R = 30


def network(cx: float, order: list[str], title: str) -> None:
    xin, xhid, xout = cx - 170, cx, cx + 170
    text(title, cx, 160, size=24, color="#1e40af", center=True)
    for k in order:  # edges first so nodes sit on top
        hy = HID_Y[order.index(k)]
        colour = NEURONS[k][1]
        for iy in IN_Y:
            line((xin + R, iy), (xhid - R, hy), colour)
        for oy in OUT_Y:
            line((xhid + R, hy), (xout - R, oy), colour)
    for i, iy in enumerate(IN_Y):
        node(xin, iy, f"x{i + 1}", "#e9ecef", "#495057")
    for slot, k in enumerate(order):
        node(xhid, HID_Y[slot], k, *NEURONS[k])
    for o, oy in enumerate(OUT_Y):
        node(xout, oy, f"y{o + 1}", "#e9ecef", "#495057")
    text("f(x) is identical", cx, 600, size=22, color="#2f9e44", center=True)


text("Reordering hidden neurons: same function, different weights", 600, 45, size=28, color="#1e40af", center=True)
text("each colour is one neuron; it keeps all its incoming and outgoing connections", 600, 95, size=18,
     color="#374151", center=True)
network(310, ["1", "2", "3", "4"], "network as trained")
network(890, ["3", "4", "1", "2"], "same network, neurons reordered")

# the transformation between the two
text("W1 → P W1", 600, 300, size=20, color="#e8590c", center=True)
text("b1 → P b1", 600, 330, size=20, color="#e8590c", center=True)
text("W2 → W2 Pᵀ", 600, 360, size=20, color="#e8590c", center=True)
arrow((545, 405), (655, 405), "#e8590c")
text("P reorders", 600, 425, size=18, color="#e8590c", center=True)
text("the hidden layer", 600, 450, size=18, color="#e8590c", center=True)

text("4! = 24 orderings of this one layer.  Our MLP: (256!)^5 ≈ 10^2535 orderings, all computing the same f(x).",
     600, 690, size=19, color="#374151", center=True)

doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": elements,
       "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"}, "files": {}}
out = Path(__file__).with_name("same-function-two-wirings.excalidraw")
out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out.name}: {len(elements)} elements")
