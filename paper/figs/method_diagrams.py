"""QCert 方法图。运行 python method_diagrams.py 即可重新绘制三图。

输出到脚本所在文件夹，包含排版用 PDF、分组 SVG、高清 PNG 和合并预览。
只使用 method_assets 中的两张 SSDD 原始分辨率中心裁剪图，无需实验环境。
可选参数 --dpi 1200 可更改 PNG 分辨率，默认 600。矢量图尺寸保持不变。
"""

import argparse
from pathlib import Path
import base64
import math
import io
from xml.sax.saxutils import escape
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
import pymupdf

HERE = Path(__file__).resolve().parent
DEST = HERE
ART = HERE / "method_assets"
DEFAULT_DPI = 600
PNG_DPI = DEFAULT_DPI
FONTS = {
    "c": ("msyh.ttc", "Microsoft YaHei", "normal", "normal"),
    "cb": ("msyhbd.ttc", "Microsoft YaHei", "bold", "normal"),
    "s": ("arial.ttf", "Arial", "normal", "normal"),
    "sb": ("arialbd.ttf", "Arial", "bold", "normal"),
    "i": ("timesi.ttf", "Times New Roman", "normal", "italic"),
    "r": ("times.ttf", "Times New Roman", "normal", "normal"),
    "b": ("timesbd.ttf", "Times New Roman", "bold", "normal"),
}
for key, (filename, *_) in FONTS.items():
    fm.registerFont(TTFont(key, str(Path("C:/Windows/Fonts") / filename)))
ink = "#1B3248"
wire = "#263C52"
slate = "#4F667B"
muted = "#8194A4"
white = "#FFFFFF"
blue = "#285C96"
sky = "#AAD3F5"
ice = "#F3F8FE"
blue2 = "#4C92CF"
jade = "#00786D"
mint = "#A1DFCE"
light = "#F0FAF7"
sea = "#389F94"
amber = "#AE5019"
sun = "#FFC476"
cream = "#FFF7E9"
orange = "#D9712A"
purple = "#665092"
lilac = "#DBD0F4"
rose = "#C45950"
grey = "#D1DBE4"


def fade(c, t):
    return blend(c, white, t)


def blend(a, b, t):
    return "#" + "".join(
        f"{round(int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t):02x}"
        for i in (1, 3, 5)
    )


def width(s, size, font):
    return fm.stringWidth(s, font, size)


def style(fill, edge, lw, dash):
    return (
        'fill="'
        + (fill or "none")
        + '" stroke="'
        + (edge or "none")
        + f'" stroke-width="{lw}" stroke-linejoin="round"'
        + (' stroke-dasharray="' + " ".join(map(str, dash)) + '"' if dash else "")
    )


class Board:
    def __init__(self, name, h, w=1400):
        self.name = name
        self.w = w
        self.h = h
        self.base = DEST / name
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
            f"<title>{name}</title>",
        ]
        self.scale = 460 / w
        self.pdf = canvas.Canvas(
            str(self.base.with_suffix(".pdf")),
            pagesize=(w * self.scale, h * self.scale),
            invariant=1,
            initialFontName="s",
        )
        self.pdf.setTitle("QCert | " + name)
        self.pdf.setAuthor("QCert")
        self.pdf.scale(self.scale, self.scale)
        self.pdf.setLineJoin(1)
        self.rect(0, 0, w, h, white, None)

    def start(self, key):
        self.svg.append(f'<g id="{key}">')
        self.pdf.saveState()

    def stop(self):
        self.svg.append("</g>")
        self.pdf.restoreState()

    def setstyle(self, fill, edge, lw, dash=None):
        c = self.pdf
        if edge:
            c.setStrokeColor(HexColor(edge))
            c.setLineWidth(lw)
        if fill:
            c.setFillColor(HexColor(fill))
        c.setDash(dash or [])

    def rect(self, x, y, w, h, fill=white, edge=wire, lw=2, rad=0, dash=None):
        self.setstyle(fill, edge, lw, dash)
        self.pdf.roundRect(
            x, self.h - y - h, w, h, rad, stroke=int(bool(edge)), fill=int(bool(fill))
        )
        self.svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" {style(fill, edge, lw, dash)}/>'
        )

    def circle(self, x, y, r, fill=white, edge=wire, lw=2):
        self.setstyle(fill, edge, lw)
        self.pdf.circle(x, self.h - y, r, stroke=int(bool(edge)), fill=int(bool(fill)))
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" {style(fill, edge, lw, None)}/>')

    def path(self, pts, fill=None, edge=wire, lw=2, dash=None, closed=False):
        self.setstyle(fill, edge, lw, dash)
        p = self.pdf.beginPath()
        for j, (x, y) in enumerate(pts):
            if j:
                p.lineTo(x, self.h - y)
            else:
                p.moveTo(x, self.h - y)
        if closed:
            p.close()
        self.pdf.drawPath(p, stroke=int(bool(edge)), fill=int(bool(fill)))
        element = "polygon" if closed else "polyline"
        self.svg.append(
            f'<{element} points="'
            + " ".join(f"{x:.3f},{y:.3f}" for x, y in pts)
            + f'" {style(fill, edge, lw, dash)}/>'
        )

    def poly(self, pts, fill, edge=wire, lw=1.8):
        self.path(pts, fill, edge, lw, closed=True)

    def line(self, *pts, color=wire, lw=2.45, dash=None):
        self.path(pts, None, color, lw, dash)

    def arrow(self, *pts, color=wire, lw=2.55, dash=None, size=12, dual=False):
        pts = list(pts)

        def head(a, b):
            x, y = a
            dx = x - b[0]
            dy = y - b[1]
            L = math.hypot(dx, dy)
            dx *= size / L
            dy *= size / L
            self.poly(
                [
                    (x, y),
                    (x - dx - 0.446 * dy, y - dy + 0.446 * dx),
                    (x - dx + 0.446 * dy, y - dy - 0.446 * dx),
                ],
                color,
                None,
            )
            return (x - 0.82 * dx, y - 0.82 * dy)

        pts[-1] = head(pts[-1], pts[-2])
        if dual:
            pts[0] = head(pts[0], pts[1])
        self.line(*pts, color=color, lw=lw, dash=dash)

    def txt(self, x, y, s, size=24, font="c", color=ink, align="center"):
        f = FONTS[font]
        xx = x - {"center": 0.5, "left": 0, "right": 1}[align] * width(s, size, font)
        yy = y + size * (0.365 if font.startswith("c") else 0.325)
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawString(xx, self.h - yy, s)
        self.svg.append(
            f'<text x="{xx:.3f}" y="{yy:.3f}" font-size="{size}" font-weight="{f[2]}" font-style="{f[3]}" font-family="{f[1]}" fill="{color}">{escape(s)}</text>'
        )

    def sym(self, x, y, t, sub="", size=33, color=ink):
        a = width(t, size, "i")
        b = width(sub, size * 0.72, "i")
        self.txt(x - b / 2, y - 1, t, size, "i", color)
        if sub:
            self.txt(x + a / 2 + 0.6, y + size * 0.24, sub, size * 0.72, "i", color)

    def dot(self, x, y, col=wire, r=4.6):
        self.circle(x, y, r, col, None)

    def box(self, x, y, w, h, s, fill, edge=wire, sz=23, font="c", rad=7, fg=ink):
        self.rect(x - w / 2, y - h / 2, w, h, fill, edge, 1.9, rad)
        if s:
            self.txt(x, y, s, sz, font, fg)

    def group(self, x, y, w, h, t, col, fill=white, sz=25, pos=None, rad=16):
        self.rect(x, y, w, h, fill, fade(col, 0.23), 2.15, rad, [12, 7])
        if t:
            cx = x + w / 2 if pos is None else pos
            ww = width(t, sz, "cb") + 25
            self.rect(cx - ww / 2, y - 15, ww, 30, white, None, rad=4)
            self.txt(cx, y, t, sz, "cb", col)

    def op(self, x, y, s, col=wire, fill=white, r=23):
        self.circle(x, y, r, fill, col, 2.6)
        if s in ["-", "+", "*", ">", "/"]:
            z = r * 0.49
            if s in "+-/":
                self.line((x - z, y), (x + z, y), color=col, lw=3.2)
            if s == "+":
                self.line((x, y - z), (x, y + z), color=col, lw=3.2)
            if s == "/":
                for j in [-1, 1]:
                    self.dot(x, y + j * z * 0.75, col, 2.35)
            if s == "*":
                for j in [-1, 1]:
                    self.line(
                        (x - z * 0.81, y - z * 0.81 * j),
                        (x + z * 0.81, y + z * 0.81 * j),
                        color=col,
                        lw=3.5,
                    )
            if s == ">":
                self.line(
                    (x - z * 0.74, y - z), (x + z, y), (x - z * 0.74, y + z), color=col, lw=3.7
                )
        else:
            self.txt(x, y, s, r, "sb", col)

    def raster(self, x, y, w, h, src):
        binary = src.read_bytes()
        self.pdf.drawImage(ImageReader(io.BytesIO(binary)), x, self.h - y - h, w, h)
        self.svg.append(
            f'<image x="{x}" y="{y}" width="{w}" height="{h}" xlink:href="data:image/png;base64,{base64.b64encode(binary).decode()}" />'
        )

    def save(self):
        self.pdf.showPage()
        self.pdf.save()
        self.base.with_suffix(".svg").write_text("\n".join(self.svg + ["</svg>"]), encoding="utf8")
        with pymupdf.open(self.base.with_suffix(".pdf")) as d:
            pix = d[0].get_pixmap(dpi=PNG_DPI, alpha=False)
            pix.save(self.base.with_suffix(".png"))
            print(f"{self.name}: {pix.width} x {pix.height} px, {pix.xres} dpi + PDF + SVG")


def grid(g, x, y, w, n, col, base, mask=(), mc=None, edge=None, depth=0, tilt=0):
    # Cells are schematics. No measured heat maps.
    cw = w / n

    def pt(u, v):
        return (x + u * cw, y + v * cw + tilt * (n - u) / n)

    if depth:
        dx, dy = depth, -depth * 0.62

        def ext(p):
            return (p[0] + dx, p[1] + dy)

        a, b, c = pt(0, 0), pt(n, 0), pt(n, n)
        g.poly([a, ext(a), ext(b), b], fade(col, 0.64), col, 1.5)
        g.poly([b, ext(b), ext(c), c], fade(col, 0.28), col, 1.5)
    g.poly([pt(0, 0), pt(n, 0), pt(n, n), pt(0, n)], base, col, 1.5)
    for i, j in mask:
        g.poly([pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)], mc or col, None)
    for i in range(1, n):
        g.line(pt(i, 0), pt(i, n), color=edge or fade(col, 0.45), lw=1.15)
        g.line(pt(0, i), pt(n, i), color=edge or fade(col, 0.45), lw=1.15)
    g.poly([pt(0, 0), pt(n, 0), pt(n, n), pt(0, n)], None, col, 1.6)


def volume(g, x, y, w, h, layers, col, dep=10, skew=0.42):
    # Classic axonometric feature tensors with channels in depth.
    s = w * skew
    for i in reversed(range(layers)):
        a = x + i * dep
        b = y - (h + s) / 2 - i * dep * 0.2
        c = fade(col, 0.20 + i * 0.12)
        g.poly(
            [(a, b), (a + dep, b - dep * 0.2), (a + w + dep, b + s - dep * 0.2), (a + w, b + s)],
            fade(col, 0.7),
            col,
            1.45,
        )
        g.poly(
            [
                (a + w, b + s),
                (a + w + dep, b + s - dep * 0.2),
                (a + w + dep, b + s + h - dep * 0.2),
                (a + w, b + s + h),
            ],
            fade(col, 0.07 + i * 0.12),
            col,
            1.45,
        )
        g.poly([(a, b), (a + w, b + s), (a + w, b + h + s), (a, b + h)], c, col, 1.45)


def maps(g, x, y, col, candidates=False):
    for j in (2, 1, 0):
        n = 6 - j
        z = 62 - 10 * j
        coords = [(1, 1), (2, 4), (4, 2)] if not j else [(1, 1), (n - 1, n - 2)]
        grid(
            g,
            x + j * 29,
            y - z / 2 - j * 17,
            z,
            n,
            col,
            white if candidates else fade(col, 0.84),
            coords if candidates else [],
            mc=col,
            depth=4,
        )


def code(g, x, y, t="A", bg=None, col=None, w=105, h=60):
    if not col:
        col = blue if t == "A" else jade
    for j in [-1, 1]:
        for a in range(-2, 3):
            g.line((x + j * (w / 2 - 9), y + a * 10), (x + j * w / 2, y + a * 10), color=col, lw=2.5)
    g.rect(x - w / 2 + 9, y - h / 2, w - 18, h, bg or fade(col, 0.87), col, 2, 5)
    g.sym(x, y, "T", t, 32, col)


def sheet(g, x, y, col, w=64, h=42):
    g.rect(x, y, w, h, white, col, 1.9, 2)
    g.rect(x + 1, y + 1, w - 2, h * 0.24, fade(col, 0.15), None)
    for i in [1, 2]:
        g.line((x + w * i / 3, y + h * 0.24), (x + w * i / 3, y + h), color=fade(col, 0.16), lw=1.3)
    for i in [1, 2]:
        g.line(
            (x, y + h * (0.24 + i * 0.253)),
            (x + w, y + h * (0.24 + i * 0.253)),
            color=fade(col, 0.16),
            lw=1.3,
        )


def sar_img(g, y, stem, stack=True):
    path = ART / (stem + ".png")
    if not path.is_file():
        raise FileNotFoundError(f"缺少 SAR 示意图，请保留随附的素材文件夹。缺失文件为 {path}")
    x = 9
    if stack:
        for i in [2, 1]:
            g.rect(x + 8 * i, y - 49 - 7 * i, 98, 98, fade(slate, 0.74 + 0.07 * i), slate, 1.5)
    g.raster(x, y - 49, 98, 98, path)
    g.rect(x, y - 49, 98, 98, None, ink, 1.45)


def detector(g, y, conf, stem, tag):
    g.start("detector_" + conf)
    c = blue if conf == "A" else jade
    sar_img(g, y, stem)
    g.txt(65, y + 74, tag, 23)
    g.group(153, y - 97, 348, 187, "YOLO11n  ·  " + conf, slate, sz=25)
    g.arrow((124, y), (180, y))
    for i, (x, w, h) in enumerate([(182, 24, 90), (218, 19, 67), (253, 17, 42)]):
        volume(g, x, y, w, h, i + 1, "#5788B8", 8, 0.67)
    g.txt(238, y + 69, "特征提取", 22)
    g.line((295, y), (315, y))
    g.line((315, y - 52), (315, y + 52))
    g.dot(315, y)
    for i, (dy, s) in enumerate([(-52, 40), (0, 34), (52, 28)]):
        yy = y + dy
        g.arrow((315, yy), (345, yy), size=10)
        grid(g, 346, yy - s / 2, s, 6 - 2 * i, c, fade(c, 0.84), depth=5)
        g.txt(402, yy, ["80²", "40²", "20²"][i], 23, "s", ink, "left")
        g.line((444, yy), (466, yy))
    g.line((466, y - 52), (466, y + 52))
    g.dot(466, y)
    g.arrow((466, y), (588, y))
    g.sym(532, y - 25, "p", conf, 31, c)
    g.stop()


def architecture():
    """图 1　从源端标定到目标端判决。"""
    g = Board("01_architecture", 615)
    u, v = 124, 511
    detector(g, u, "A", "000729", "标定图像")
    detector(g, v, "B", "000739", "待测图像")
    g.start("shared_weights")
    g.arrow((227, 223), (227, 396), color=slate, lw=2.4, dual=True, dash=[7, 6])
    g.rect(213, 292, 28, 45, white, None)
    g.txt(227, 313, "同一组权重", 24, "cb", slate)
    g.stop()
    g.start("source_calibration")
    g.group(563, 27, 828, 187, "源配置标定", blue, pos=794)
    g.box(647, u, 116, 55, "分数构造", fade(sky, 0.37), blue, 23)
    g.arrow((705, u), (779, u))
    g.sym(742, u - 26, "Z", "A", 32, blue)
    # Excluded padding and two protected regions.
    keep = [
        (i, j)
        for i in range(8)
        for j in range(1, 7)
        if not (i in (1, 2) and j in (2, 3)) and not (i in (5, 6) and j in (4, 5))
    ]
    grid(g, 780, u - 39, 78, 8, blue, white, keep, fade(blue2, 0.32), edge=fade(blue, 0.58))
    g.txt(819, u + 64, "背景筛选", 22)
    g.arrow((859, u), (906, u))
    for i in range(10):
        col = fade(blue, 0.88 - i * 0.052) if i < 7 else [sun, orange, fade(blue, 0.13)][i - 7]
        g.rect(907 + i * 14, u - 18, 14, 36, col, white, 1.4)
    g.rect(907, u - 18, 140, 36, None, blue, 1.65)
    g.txt(977, u + 64, "分位数", 22)
    g.txt(1018, 53, "1 − α", 26, "i", amber)
    g.arrow((1018, 71), (1018, u - 20), color=orange, size=11)
    g.arrow((1047, u), (1135, u))
    g.sym(1091, u - 26, "λ", "A", 32, blue)
    g.box(1177, u, 82, 55, "编码", fade(sky, 0.37), blue, 24)
    g.sym(1177, 51, "h", "A", 31, blue)
    g.arrow((1177, 72), (1177, 96), color=blue, size=10)
    g.arrow((1218, u), (1257, u))
    code(g, 1311, u, "A")
    g.stop()
    g.start("configuration_change")
    g.group(353, 251, 1038, 126, "QCert  ·  阈值迁移（图 2）", amber, pos=710)
    for yy, c, s in [(289, blue, "A"), (343, jade, "B")]:
        sheet(g, 382, yy - 17, c, 54, 34)
        g.txt(490, yy, "配置 " + s, 23, "c", c)
        g.arrow((540, yy), (620, yy), color=c)
        g.sym(654, yy, "h", s, 31, c)
        g.arrow((688, yy), (760, yy), color=c)
    g.box(835, 316, 148, 80, "单位比值", fade(sun, 0.52), amber, 24)
    g.arrow((909, 316), (1014, 316), color=amber, lw=3)
    g.arrow((1311, u + 30), (1311, 232), (1040, 232), (1040, 290), color=orange, lw=3.3)
    g.op(1040, 316, "*", amber, cream, 25)
    g.arrow((1066, 316), (1120, 316), color=amber, lw=3)
    g.box(1177, 316, 112, 54, "取整", fade(sun, 0.52), amber, 24)
    g.arrow((1233, 316), (1257, 316), color=amber, lw=3)
    code(g, 1311, 316, "B")
    g.stop()
    g.start("inference")
    g.group(563, 414, 828, 187, "无除法整数判决（图 3）", jade, pos=793)
    g.box(647, v, 116, 88, "", fade(mint, 0.37), jade)
    g.txt(647, v - 20, "logit", 25, "s")
    g.txt(647, v + 17, "块统计", 23)
    g.arrow((705, v), (762, v))
    g.dot(733, v)
    g.line((733, v - 53), (733, v + 53))
    for y, s, c in [(v - 53, "s", jade), (v, "μ", purple), (v + 53, "σ", blue)]:
        if y != v:
            g.arrow((733, y), (762, y))
        grid(g, 764, y - 17, 34, 4, c, fade(c, 0.83), depth=5)
        g.sym(827, y, s, "", 29, c)
        g.arrow((847, y), (900, y))
        g.box(950, y, 98, 40, "量化", fade(c, 0.83), c, 22)
        g.arrow((999, y), (1095, y))
        g.sym(1047, y - 20, "q", s, 28, c)
    g.box(1157, v, 122, 146, "", fade(mint, 0.46), jade)
    g.op(1157, v - 23, ">", jade, white, 26)
    g.txt(1157, v + 30, "比较", 23)
    g.arrow((1311, 346), (1311, 396), (1157, 396), (1157, v - 74), color=orange, lw=3.3)
    g.arrow((1219, v), (1264, v))
    maps(g, 1267, v, jade, True)
    g.txt(1311, v + 63, "候选掩膜", 22)
    g.stop()
    g.save()


def scale_transfer():
    """图 2　单位换算与最近整数舍入。"""
    g = Board("02_scale_transfer", 382)
    g.start("units")
    for y, c, t in [(74, blue, "A"), (265, jade, "B")]:
        g.group(10, y - 49, 354, 156, "配置 " + t, c, sz=24, pos=114)
        for i, s in enumerate(("s", "σ")):
            yy = y + i * 66
            g.box(75, yy, 83, 43, "", fade(c, 0.87), c)
            g.sym(75, yy, "Δ", s, 31, c)
        g.arrow((117, y), (271, y))
        g.arrow((117, y + 66), (161, y + 66))
        g.box(205, y + 66, 86, 43, "", fade(c, 0.91), c)
        g.txt(198, y + 67, "× 2", 28, "r")
        g.txt(223, y + 57, "k", 21, "i")
        g.arrow((248, y + 66), (298, y + 66), (298, y + 27))
        g.op(298, y, "/", c, white, 25)
        g.sym(396, y - 26, "h", t, 32, c)
    g.stop()
    g.start("rescale")
    # First reconstruct the threshold in source units, then encode in B.
    g.group(442, 25, 441, 347, "阈值重编码", amber, sz=24)
    g.arrow((323, 74), (503, 74), color=blue, lw=3)
    g.op(530, 74, "*", amber, cream, 26)
    code(g, 716, 74, "A", w=120, h=58)
    g.arrow((656, 74), (557, 74), color=blue, lw=3)
    g.arrow((530, 101), (530, 190), (597, 190), color=amber, lw=3)
    g.sym(593, 140, "h", "A", 31, amber)
    g.sym(632, 140, "T", "A", 31, amber)
    g.arrow((323, 265), (624, 265), (624, 217), color=jade, lw=3)
    g.op(624, 190, "/", amber, cream, 26)
    g.arrow((651, 190), (722, 190), color=amber, lw=3)
    g.box(776, 190, 106, 55, "取整", fade(sun, 0.5), amber, 24)
    g.arrow((776, 218), (776, 274), color=amber, lw=3)
    code(g, 776, 305, "B", w=110, h=58)
    g.stop()
    g.start("code_projection")
    g.line((914, 12), (914, 372), color=muted, lw=2, dash=[6, 6])
    # Both rows use the same numerical origin. Source and target pitch differ.
    x0 = 993
    pitch = 38
    ratio = 2.4
    xa = x0 + pitch * 3 * ratio
    xb = x0 + pitch * 7
    xo = x0 + pitch * 3
    g.txt(1159, 26, "等值换算示意", 25, "cb", ink)
    for y, c, step, n, idx, name in [
        (104, blue, ratio * pitch, 5, 3, "A"),
        (292, jade, pitch, 11, 7, "B"),
    ]:
        g.txt(950, y, name, 29, "b", c)
        g.line((x0, y), (x0 + step * (n - 1), y), color=c, lw=2.6)
        for i in range(n):
            old = name == "B" and i == 3
            col = rose if old else c
            fg = white if i == idx else col
            bg = col if i == idx else fade(col, 0.92)
            xx = x0 + i * step
            g.rect(xx - 16, y - 21, 32, 42, bg, col, 2.0, 4)
            g.txt(xx, y, str(i), 22, "sb" if i == idx or old else "s", fg)
    for x, y, w, col, t in [(x0, 64, pitch * ratio, blue, "A"), (x0, 330, pitch, jade, "B")]:
        g.line(
            (x, y - 6),
            (x, y + 6),
            (x, y),
            (x + w, y),
            (x + w, y - 6),
            (x + w, y + 6),
            color=col,
            lw=1.8,
        )
        g.sym(x + w / 2, y + (-16 if t == "A" else 21), "h", t, 26, col)
    g.arrow((xa - 9, 126), (xa - 9, 152), (xo, 152), (xo, 269), color=rose, lw=2.6, dash=[7, 5])
    g.arrow((xa, 126), (xa, 230), (xb, 230), (xb, 269), color=orange, lw=3.3)
    g.txt(xo - 15, 201, "原码复用", 22, "cb", rose, "right")
    g.txt(xa + 17, 201, "换算", 22, "cb", amber, "left")
    g.txt(xa - 17, 214, "7.2", 24, "s", amber, "right")
    g.dot(xa, 230, orange, 4.4)
    g.stop()
    g.save()


def integer_gate():
    """图 3　三尺度块统计与移位、乘法双支路。"""
    g = Board("03_integer_gate", 451)
    g.start("aligned_windows")
    g.group(9, 26, 395, 413, "三尺度空间对齐", slate)
    for i, (cy, n, c) in enumerate([(111, 8, "#128A82"), (241, 4, "#236A95"), (371, 2, "#4C5D89")]):
        x = 25
        w = 90
        y = cy - w / 2
        off = 9
        grid(g, x, y, w, 10, c, fade(c, 0.91), [(6, 4)], mc=orange, edge=fade(c, 0.62), depth=7)
        a, b = x + 7 * off, y + 4 * off
        g.rect(a - off, b, off, off, sun, amber, 1.8)
        x2 = 181
        size = [79, 64, 50][i]
        for j in (0, 1):
            g.line((a, b + j * off), (x2, cy + size * (j - 0.5)), color=amber, lw=1.75, dash=[5, 4])
        grid(g, x2, cy - size / 2, size, n, c, fade(c, 0.75), edge=fade(c, 0.33), depth=5)
        g.txt(149, cy, ["80²", "40²", "20²"][i], 20, "sb", c)
        g.txt(x2 + size / 2, cy + size / 2 + 18, str(n) + " × " + str(n), 21, "s", c)
        # All cells of all three aligned regions are taken before masking.
        if i == 1:
            g.arrow((x2 + size + 6, cy), (313, cy))
        else:
            g.arrow((x2 + size + 6, cy), (352, cy), (352, 214 if not i else 268))
    g.box(352, 241, 76, 52, "拼接", ice, slate, 23)
    g.arrow((390, 241), (450, 241))
    g.stop()
    g.start("block_vector")
    cx = 470
    # Packed vector: the segment lengths are exactly 64:16:4.
    for i in range(84):
        c = "#128A82" if i < 64 else ("#236A95" if i < 80 else "#4C5D89")
        g.rect(cx - 18, 73 + i * 3.75, 36, 3.75, fade(c, 0.31), white, 0.65)
    g.rect(cx - 18, 73, 36, 315, None, wire, 1.55)
    g.txt(cx, 415, "84", 25, "sb")
    g.stop()
    g.start("block_statistics_and_quantization")
    g.group(520, 26, 290, 413, "块统计与量化", blue)
    for j, (y, s, c) in enumerate([(88, "s", jade), (204, "μ", purple), (320, "σ", blue)]):
        if j == 0:
            g.arrow((489, y), (715, y))
        else:
            g.arrow((489, y), (539, y))
            g.box(595, y, 110, 56, "中位数" if j == 1 else "标准差", fade(c, 0.86), c, 23)
            g.arrow((650, y), (715, y))
        g.sym(683, y - 25, s, "", 31, c)
        g.box(754, y, 76, 56, "", fade(c, 0.86), c)
        g.sym(754, y, "Q", s if j == 2 else "s", 30, c)
    g.txt(595, 373, "带下限", 21, "c", blue)
    g.txt(754, 374, "≥ 1", 24, "s", blue)
    for y in (204, 320):
        g.txt(846, y + 23, "广播", 20, "c", slate)
    g.stop()
    g.start("signed_integer_gate")
    g.group(883, 26, 349, 413, "有符号整数比较", jade)
    for yy, q, c in [(88, "s", jade), (204, "μ", purple), (320, "σ", blue)]:
        g.sym(845, yy - 25, "q", q, 32, c)
    g.arrow((793, 88), (911, 88))
    g.arrow((793, 204), (938, 204), (938, 115))
    g.op(938, 88, "-", jade, light, 26)
    g.arrow((964, 88), (1006, 88))
    g.box(1058, 88, 101, 54, "<< 16", fade(mint, 0.47), jade, 26, "sb")
    g.arrow((1109, 88), (1170, 88), (1170, 171), color=jade, lw=3)
    g.arrow((793, 320), (1031, 320))
    g.op(1058, 320, "*", amber, cream, 26)
    code(g, 948, 391, "B", w=97, h=54)
    g.arrow((997, 391), (1058, 391), (1058, 347), color=orange, lw=3)
    g.arrow((1084, 320), (1170, 320), (1170, 237), color=amber, lw=3)
    g.op(1170, 204, ">", jade, light, 32)
    g.sym(1195, 133, "L", "", 29, jade)
    g.sym(1195, 274, "R", "", 29, amber)
    g.arrow((1202, 204), (1277, 204))
    maps(g, 1279, 206, jade, True)
    g.txt(1332, 272, "候选掩膜", 22, "c", jade)
    g.stop()
    g.save()


def preview():
    names = ["01_architecture", "02_scale_transfer", "03_integer_gate"]
    rows = []
    for name in names:
        with Image.open(DEST / (name + ".png")) as im:
            rows.append(
                im.convert("RGB").resize(
                    (1680, round(im.height * 1680 / im.width)), Image.Resampling.LANCZOS
                )
            )
    page = Image.new("RGB", (1730, 145 + sum(im.height for im in rows)), white)
    y = 21
    for i, row in enumerate(rows):
        page.paste(row, (25, y))
        y += row.height
        if i < 2:
            page.paste(grey, (30, y + 25, 1700, y + 27))
            y += 52
    page.save(HERE / "method_preview.png")


def draw_all(dpi=DEFAULT_DPI):
    """根据矢量图元绘图，PNG 按给定分辨率从 PDF 页面直接渲染。"""
    global PNG_DPI
    if dpi <= 0:
        raise ValueError("DPI must be a positive integer")
    PNG_DPI = dpi
    architecture()
    scale_transfer()
    integer_gate()
    preview()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="PNG 分辨率，默认 600 dpi")
    draw_all(parser.parse_args().dpi)
