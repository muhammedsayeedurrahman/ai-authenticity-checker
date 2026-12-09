"""Build the ProofyX CresIgnite Project Expo 2K26 deck ON the official template.

Every template element is kept as-is: header banner, slide titles, team-name
oval, Crescent logo, blue footer bar, slide numbers. Only each slide's body
text box is repurposed and native tiles/diagrams/pictures are added into the
empty space below the title. No slide is added or removed (all 7 are used).

Numbers are the honest, measured ones from docs/pitch/assets (see
memory: proofyx-live-build-measurements) -- the 82.5% held-out headline is
always shown next to the lower in-domain/out-of-domain spot-check numbers,
never alone.

Usage: python scripts/build_cresignite_deck.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(r"C:\Users\HP\Downloads\CresIgnite-CSE Project Expo template.pptx")
ASSETS = ROOT / "docs" / "pitch" / "assets"
OUT = ROOT / "docs" / "pitch" / "ProofyX_CresIgnite_Deck.pptx"

NAVY = RGBColor(0x1F, 0x49, 0x7D)
BLUE = RGBColor(0x00, 0x70, 0xC0)
GREEN = RGBColor(0x2E, 0x9E, 0x5B)
ORANGE = RGBColor(0xF7, 0x96, 0x46)
VIOLET = RGBColor(0x5B, 0x5B, 0xD6)
GREY = RGBColor(0x55, 0x5F, 0x6B)
SLATE = RGBColor(0x3C, 0x46, 0x53)
INK = RGBColor(0x1A, 0x1A, 0x1A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PANEL = RGBColor(0xF5, 0xF8, 0xFC)
PANEL_EDGE = RGBColor(0xDC, 0xE6, 0xF2)
TILE_BLUE = RGBColor(0xEA, 0xF2, 0xFB)
TILE_GREEN = RGBColor(0xE8, 0xF5, 0xEE)
TILE_ORANGE = RGBColor(0xFF, 0xF4, 0xE5)
TILE_VIOLET = RGBColor(0xEE, 0xF0, 0xFF)
TILE_BLUE_EDGE = RGBColor(0xB7, 0xCC, 0xE6)
BLUE_LIGHT = RGBColor(0x5B, 0x9B, 0xD5)
ORANGE_DARK = RGBColor(0xD9, 0x6B, 0x1F)
BLUE_RAMP = [RGBColor(0xF2, 0xF7, 0xFD), RGBColor(0xE3, 0xEF, 0xFB),
             RGBColor(0xD2, 0xE6, 0xF8), RGBColor(0xC2, 0xDC, 0xF5)]

TEAM = "ProofyX"
FOOTER = "CresIgnite Project Expo 2K26 \u00b7 ProofyX \u00b7 PS 17"


# ----------------------------------------------------------------- helpers
@dataclass(frozen=True)
class Line:
    text: str
    size: float = 12
    bold: bool = False
    italic: bool = False
    color: RGBColor = INK
    bullet: bool = False
    after: float = 3
    before: float = 0
    align: PP_ALIGN | None = None


def H(text, size=14.5, after=3, before=4, align=None):
    return Line(text, size=size, bold=True, color=NAVY, after=after, before=before, align=align)


def B(text, size=12, after=3):
    return Line(text, size=size, bullet=True, after=after)


def P(text, size=12, after=3, color=INK):
    return Line(text, size=size, after=after, color=color)


def Italic(text, size=11, after=3, color=GREY):
    return Line(text, size=size, italic=True, color=color, after=after)


def by_id(slide, shape_id):
    for s in slide.shapes:
        if s.shape_id == shape_id:
            return s
    raise KeyError(shape_id)


def set_single_run(shape, text, size=None, bold=None, color=None, font=None):
    tf = shape.text_frame
    first = tf.paragraphs[0]
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    runs = first.runs
    if runs:
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        run = runs[0]
    else:
        run = first.add_run()
    run.text = text
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    if font:
        run.font.name = font


def no_bullet(p):
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont", "a:buSzPct", "a:buClr"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    pPr.append(OxmlElement("a:buNone"))
    pPr.set("marL", "0")
    pPr.set("indent", "0")


def _add_run(p, text, size, bold=False, italic=False, color=INK):
    r = p.add_run()
    r.text = text
    r.font.size, r.font.bold, r.font.italic = Pt(size), bold, italic
    r.font.color.rgb = color
    r.font.name = "Arial"
    return r


def write(tf, lines):
    tf.clear()
    for k, ln in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        no_bullet(p)
        text = ln.text
        prefix = "\u2022  " if ln.bullet else ""
        if text.startswith("**") and "**" in text[2:]:
            lead, rest = text[2:].split("**", 1)
            _add_run(p, prefix + lead, ln.size, bold=True, italic=ln.italic,
                      color=ln.color if ln.color != INK else NAVY)
            _add_run(p, rest, ln.size, bold=False, italic=ln.italic, color=ln.color)
        else:
            _add_run(p, prefix + text, ln.size, bold=ln.bold, italic=ln.italic, color=ln.color)
        p.space_after, p.space_before = Pt(ln.after), Pt(ln.before)
        p.alignment = PP_ALIGN.LEFT if ln.align is None else ln.align


def place(shape, left, top, width, height):
    shape.left, shape.top, shape.width, shape.height = (
        Inches(left), Inches(top), Inches(width), Inches(height))


def textbox(slide, left, top, width, height, lines, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    write(tf, lines)
    return tb


def rounded(slide, left, top, width, height, fill, edge=None, radius=0.08, edge_w=1.5):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                                  Inches(width), Inches(height))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if edge is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = edge
        shp.line.width = Pt(edge_w)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top, tf.margin_bottom = Inches(0.06), Inches(0.04)
    return shp


def tile(slide, left, top, width, height, lines, fill, edge, anchor=MSO_ANCHOR.TOP):
    shp = rounded(slide, left, top, width, height, fill, edge)
    shp.text_frame.vertical_anchor = anchor
    write(shp.text_frame, lines)
    return shp


def accent_card(slide, left, top, width, height, lines, accent,
                 bg=WHITE, edge=PANEL_EDGE, anchor=MSO_ANCHOR.MIDDLE):
    """White card with a colored left bar -- an alternative to a fully outlined tile."""
    shp = rounded(slide, left, top, width, height, bg, edge, radius=0.06, edge_w=1.0)
    shp.text_frame.vertical_anchor = anchor
    shp.text_frame.margin_left = Inches(0.28)
    write(shp.text_frame, lines)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top),
                                  Inches(0.09), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    bar.shadow.inherit = False
    return shp


def chip(slide, left, top, width, height, text, fill=TILE_BLUE, edge=TILE_BLUE_EDGE,
         size=11, color=NAVY, bold=False):
    shp = rounded(slide, left, top, width, height, fill, edge, radius=0.5, edge_w=0.75)
    tf = shp.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.0)
    tf.word_wrap = False
    write(tf, [Line(text, size=size, bold=bold, color=color, after=0, align=PP_ALIGN.CENTER)])
    return shp


def circle(slide, cx, cy, d, fill, text, size=11, color=WHITE):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2), Inches(cy - d / 2),
                                  Inches(d), Inches(d))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    tf.word_wrap = False
    write(tf, [Line(text, size=size, bold=True, color=color, after=0, align=PP_ALIGN.CENTER)])
    return shp


def arrow(slide, x1, y1, x2, y2, color=NAVY, width=1.75):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                       Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    ln = conn.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd")
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    ln.append(tail)
    return conn


def rule(slide, left, top, width, color=BLUE, weight=2.25):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(left), Inches(top),
                                       Inches(left + width), Inches(top))
    conn.line.color.rgb = color
    conn.line.width = Pt(weight)
    return conn


def caption(slide, left, top, width, text, size=11, height=0.5):
    return textbox(slide, left, top, width, height, [Italic(text, size=size, after=0)])


def badge_grid(slide, left, top, width, items, fill, edge, size=11.5, gap=0.12, row_h=0.4):
    """Wrap short chips left-to-right; returns the y just below the last row."""
    x, y = left, top
    for it in items:
        w = 0.088 * len(it) + 0.42
        if x != left and x + w > left + width:
            x, y = left, y + row_h + gap
        chip(slide, x, y, w, row_h, it, fill=fill, edge=edge, size=size, bold=True)
        x += w + gap
    return y + row_h


def num_card(slide, left, top, width, height, number, label, color, fill, edge):
    return tile(slide, left, top, width, height, [
        Line(number, size=22, bold=True, color=color, after=2, align=PP_ALIGN.CENTER),
        Line(label, size=11, color=SLATE, after=0, align=PP_ALIGN.CENTER),
    ], fill, edge, anchor=MSO_ANCHOR.MIDDLE)


def picture(slide, name, left, top, width=None, height=None):
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    return slide.shapes.add_picture(str(ASSETS / name), Inches(left), Inches(top), **kw)


def brand(slide, oval_id, footer_id=None):
    """Team oval. Call once per content slide before adding new ovals/tiles."""
    s = by_id(slide, oval_id)
    set_single_run(s, TEAM, size=11, bold=True, color=NAVY)
    tf = s.text_frame
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.word_wrap = False


def clear_body(slide, body_id):
    body = by_id(slide, body_id)
    body.text_frame.clear()
    return body


# ------------------------------------------------------------------- build
prs = Presentation(str(TEMPLATE))
slides = list(prs.slides)

# =========================================================== slide 1: title
s1 = slides[0]
tb = by_id(s1, 91)
tf = tb.text_frame
fields = [
    ("Project Title- ", "ProofyX: A Trust Engine for Deepfake & Misinformation Detection"),
    ("Theme- ", "PS 17 \u2013 Digital Truth & Misinformation Detection"),
    ("Team Name- ", TEAM),
    ("Team Member Names- ", "Muhammed Sayeedur Rahman, Mohamed Shahid, Kasin Kalith"),
]
paras = list(tf.paragraphs)
paras[0]._p.getparent().remove(paras[0]._p)  # drop the template's leading blank paragraph
paras = list(tf.paragraphs)
for p_extra in paras[len(fields):]:
    p_extra._p.getparent().remove(p_extra._p)
for i, (label, value) in enumerate(fields):
    p = paras[i]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    r1 = p.add_run()
    r1.text = label
    r2 = p.add_run()
    r2.text = value
    r1.font.name = r2.font.name = "Arial"
    r1.font.size = Pt(18)
    r2.font.size = Pt(15 if i == 0 else 16)
    r1.font.bold, r2.font.bold = True, False
    r1.font.color.rgb = NAVY
    r2.font.color.rgb = INK
    p.space_after = Pt(8)
    p.space_before = Pt(0)
    p.line_spacing = 1.0
tf.word_wrap = True
place(tb, 0.4, 3.5, 12.4, 2.0)
picture(s1, "modality_flow.png", (13.333 - 5.6) / 2, 5.75, width=5.6)
caption(s1, (13.333 - 5.6) / 2, 5.75 + 5.6 / 3.8548 + 0.02, 5.6,
        "Multimodal input \u2192 explainable trust output", size=10.5, height=0.3)

# ================================================ slide 2: proposed solution
s2 = slides[1]
brand(s2, 102)
clear_body(s2, 100)
place(by_id(s2, 100), 0, 0, 0.01, 0.01)  # shrink the now-empty template box out of the way

textbox(s2, 1.95, 0.98, 7.0, 0.28, [
    Line("PROBLEM — 60% think they can spot a deepfake. Only 0.1% actually can.",
         size=11, bold=True, color=ORANGE, after=0),
])
textbox(s2, 0.4, 1.3, 6.3, 0.75,
        [H("One trust score for any image, video or audio clip.", size=17, after=0)])
rule(s2, 0.4, 1.72, 1.1, BLUE)

cards = [
    (BLUE_LIGHT, "5 Models, 1 Score", "Ensemble + CorefakeNet fusion"),
    (BLUE, "Verdict + Grad-CAM", "Shows exactly why, not just what"),
    (NAVY, "CPU-Only", "No GPU. No cloud bill."),
]
for k, (color, label, sub) in enumerate(cards):
    y = 2.2 + k * 1.05
    t = accent_card(s2, 0.4, y, 6.3, 0.9, [
        Line(label, size=15, bold=True, color=NAVY, after=2),
        Line(sub, size=11, color=SLATE, after=0),
    ], color)
    t.text_frame.margin_left = Inches(0.95)
    circle(s2, 0.9, y + 0.45, 0.5, color, str(k + 1), size=16)

textbox(s2, 0.4, 5.5, 6.3, 0.3, [Italic("For: journalists \u00b7 moderators \u00b7 fraud cells \u00b7 citizens",
                                    size=11.5, color=SLATE, after=0)])

tile(s2, 7.05, 1.35, 2.7, 1.5, [
    Line("60%", size=32, bold=True, color=ORANGE_DARK, after=2, align=PP_ALIGN.CENTER),
    Line("think they can spot a deepfake", size=11, color=SLATE, after=0, align=PP_ALIGN.CENTER),
], TILE_ORANGE, ORANGE, anchor=MSO_ANCHOR.MIDDLE)
tile(s2, 9.95, 1.35, 2.9, 1.5, [
    Line("0.1%", size=32, bold=True, color=ORANGE_DARK, after=2, align=PP_ALIGN.CENTER),
    Line("actually can, every time", size=11, color=SLATE, after=0, align=PP_ALIGN.CENTER),
], TILE_ORANGE, ORANGE, anchor=MSO_ANCHOR.MIDDLE)
caption(s2, 7.05, 2.9, 5.8, "iProov survey, Feb 2025 \u2014 2,000 UK/US consumers.",
        size=10, height=0.3)
tile(s2, 7.05, 3.35, 5.8, 1.3, [
    Line("$893M", size=28, bold=True, color=ORANGE_DARK, after=2, align=PP_ALIGN.CENTER),
    Line("AI-fraud losses, 2025 \u2014 FBI IC3", size=10.5, color=SLATE, after=0,
         align=PP_ALIGN.CENTER),
], TILE_ORANGE, ORANGE, anchor=MSO_ANCHOR.MIDDLE)
num_card(s2, 7.05, 4.85, 5.8, 1.0, "332",
         "held-out evaluation samples — full breakdown on Project Status",
         NAVY, PANEL, PANEL_EDGE)

# ============================================= slide 3: technology / tools
s3 = slides[2]
brand(s3, 113)
clear_body(s3, 111)
place(by_id(s3, 111), 0, 0, 0.01, 0.01)

chips = ["Python", "PyTorch", "Gradio (live)", "FastAPI (v2, planned)", "ONNX export (planned)",
         "CPU-only inference"]
x = 0.4
for c in chips:
    w = 0.09 * len(c) + 0.55
    chip(s3, x, 1.35, w, 0.38, c, size=11.5)
    x += w + 0.12

TOP, H1 = 2.0, 2.3
tile(s3, 0.4, TOP, 4.1, H1, [H("Core detection models", size=14, before=0, after=4)],
     TILE_BLUE, BLUE)
badge_grid(s3, 0.6, TOP + 0.5, 3.7,
           ["DINOv2", "EfficientNetV2-S", "ResNet50", "Frequency CNN", "CorefakeNet"],
           WHITE, BLUE)

tile(s3, 4.63, TOP, 4.1, H1, [H("Fusion & explainability", size=14, before=0, after=4)],
     TILE_GREEN, GREEN)
badge_grid(s3, 4.83, TOP + 0.5, 3.7,
           ["Fusion MLP", "Grad-CAM", "Confidence bands", "Wav2Vec2 audio"],
           WHITE, GREEN)

tile(s3, 8.86, TOP, 4.06, H1, [H("Stack & serving", size=14, before=0, after=4)],
     TILE_ORANGE, ORANGE)
badge_grid(s3, 9.06, TOP + 0.5, 3.66,
           ["Python", "PyTorch", "Gradio (live)", "FastAPI*", "ONNX*", "HF datasets"],
           WHITE, ORANGE)
caption(s3, 0.4, TOP + H1 + 0.15, 12.5, "* planned for v2", size=10, height=0.3)

stats = [
    ("19.4M", "params — one shared backbone"),
    ("380×380", "input resolution"),
    ("8", "models trained end-to-end"),
    ("3", "datasets, HF-balanced"),
]
STAT_Y, STAT_H = TOP + H1 + 0.55, 1.15
for k, (num, label) in enumerate(stats):
    num_card(s3, 0.4 + k * 3.1, STAT_Y, 2.95, STAT_H, num, label, NAVY, BLUE_RAMP[k], BLUE)

# ============================================== slide 4: expected outcome
s4 = slides[3]
brand(s4, 124)
clear_body(s4, 122)
place(by_id(s4, 122), 0, 0, 0.01, 0.01)

textbox(s4, 0.4, 1.3, 12.5, 0.4, [
    H("Any media in \u2192 one explainable trust score out, in seconds.", size=15, before=0, after=0),
])
rule(s4, 0.4, 1.68, 1.1, BLUE)

cols = {"in": (0.4, 2.3), "bank": (2.95, 3.75), "fuse": (6.85, 2.55), "out": (9.55, 3.35)}
row_y, row_h = 2.0, 2.9
for key, label in [("in", "INPUT"), ("bank", "MODEL BANK"), ("fuse", "FUSION"), ("out", "OUTPUT")]:
    cx, cw = cols[key]
    textbox(s4, cx, row_y, cw, 0.26,
            [Line(label, size=10.5, bold=True, color=GREY, after=0, align=PP_ALIGN.CENTER)])

tile(s4, cols["in"][0], row_y, cols["in"][1], row_h, [
    Line("Image", size=12, bold=True, color=NAVY, after=6, align=PP_ALIGN.CENTER),
    Line("Video", size=12, bold=True, color=NAVY, after=6, align=PP_ALIGN.CENTER),
    Line("Audio", size=12, bold=True, color=NAVY, after=0, align=PP_ALIGN.CENTER),
], TILE_BLUE, BLUE, anchor=MSO_ANCHOR.MIDDLE)

bank_x, bank_w = cols["bank"]
bank_models = ["DINOv2 / ViT", "EfficientNetV2-S", "ResNet50 (face)", "Frequency CNN",
               "CorefakeNet (fast)"]
for i, m in enumerate(bank_models):
    y = row_y + i * (row_h / 5)
    tile(s4, bank_x, y, bank_w, row_h / 5 - 0.08,
         [Line(m, size=10.5, bold=True, color=NAVY, after=0, align=PP_ALIGN.CENTER)],
         TILE_VIOLET, VIOLET, anchor=MSO_ANCHOR.MIDDLE)

tile(s4, cols["fuse"][0], row_y, cols["fuse"][1], row_h, [
    Line("Learned", size=12.5, bold=True, color=NAVY, after=2, align=PP_ALIGN.CENTER),
    Line("Fusion MLP", size=12.5, bold=True, color=NAVY, after=6, align=PP_ALIGN.CENTER),
    Line("+ per-model calibration", size=10.5, italic=True, color=SLATE, after=0,
         align=PP_ALIGN.CENTER),
], TILE_GREEN, GREEN, anchor=MSO_ANCHOR.MIDDLE)

tile(s4, cols["out"][0], row_y, cols["out"][1], row_h, [
    Line("Trust Score 0\u2013100", size=12.5, bold=True, color=NAVY, after=4,
         align=PP_ALIGN.CENTER),
    Line("Verdict + confidence band", size=11, color=INK, after=4, align=PP_ALIGN.CENTER),
    Line("Grad-CAM heatmap", size=11, color=INK, after=0, align=PP_ALIGN.CENTER),
], TILE_ORANGE, ORANGE, anchor=MSO_ANCHOR.MIDDLE)

in_r = cols["in"][0] + cols["in"][1]
bank_l, bank_r = cols["bank"][0], cols["bank"][0] + cols["bank"][1]
fuse_l, fuse_r = cols["fuse"][0], cols["fuse"][0] + cols["fuse"][1]
out_l = cols["out"][0]
mid_y = row_y + row_h / 2
arrow(s4, in_r, mid_y, bank_l, mid_y, BLUE)
arrow(s4, bank_r, mid_y, fuse_l, mid_y, VIOLET)
arrow(s4, fuse_r, mid_y, out_l, mid_y, GREEN)

meth_y = row_y + row_h + 0.25
textbox(s4, 0.4, meth_y, 6.0, 0.28,
        [H("Methodology and process for implementation", size=12.5, before=0, after=0)])
textbox(s4, 8.0, meth_y, 4.9, 0.28,
        [Line("green = built \u00b7 orange = planned (v2)", size=10.5, italic=True, color=GREY,
              after=0, align=PP_ALIGN.RIGHT)])
steps = [
    ("Data collection", "3 datasets", True),
    ("Per-model training", "8 detectors", True),
    ("Fusion + calibration", "Learned MLP", True),
    ("CPU-only serving", "Live Gradio", True),
    ("FastAPI + ONNX", "v2 roadmap", False),
]
tile_y, tile_h = meth_y + 0.32, 6.85 - (meth_y + 0.32)
for k, (title, sub, done) in enumerate(steps):
    xk = 0.4 + k * 2.5
    t = tile(s4, xk, tile_y, 2.36, tile_h,
             [Line(title, size=11.5, bold=True, color=NAVY, after=1),
              Line(sub, size=10.5, color=SLATE, after=0)],
             WHITE, PANEL_EDGE, anchor=MSO_ANCHOR.MIDDLE)
    t.text_frame.margin_left = Inches(0.42)
    circle(s4, xk + 0.24, tile_y + tile_h / 2, 0.3, GREEN if done else ORANGE, str(k + 1), size=11)
    if k < len(steps) - 1:
        arrow(s4, xk + 2.36, tile_y + tile_h / 2, xk + 2.5, tile_y + tile_h / 2, GREY, 1.25)

# ================================================== slide 5: project status
s5 = slides[4]
brand(s5, 135)
clear_body(s5, 133)
place(by_id(s5, 133), 0, 0, 0.01, 0.01)

textbox(s5, 0.4, 1.3, 6.3, 0.4, [
    H("Feasibility, measured honestly", size=15, before=0, after=0),
])
rule(s5, 0.4, 1.68, 1.1, BLUE)
tile(s5, 0.4, 1.8, 3.05, 0.95, [
    Line("82.5%", size=24, bold=True, color=BLUE, after=2, align=PP_ALIGN.CENTER),
    Line("held-out accuracy", size=11, color=SLATE, after=0, align=PP_ALIGN.CENTER),
], TILE_BLUE, BLUE, anchor=MSO_ANCHOR.MIDDLE)
tile(s5, 3.65, 1.8, 3.05, 0.95, [
    Line("564 ms", size=24, bold=True, color=GREEN, after=2, align=PP_ALIGN.CENTER),
    Line("per image, 4.9\u00d7 faster", size=11, color=SLATE, after=0, align=PP_ALIGN.CENTER),
], TILE_GREEN, GREEN, anchor=MSO_ANCHOR.MIDDLE)
chip(s5, 0.4, 2.9, 2.9, 0.38, "8 models, built today", fill=TILE_BLUE, edge=TILE_BLUE_EDGE, size=10.5)
chip(s5, 3.45, 2.9, 3.25, 0.38, "Zero GPU, zero cloud bill", fill=TILE_GREEN, edge=GREEN, size=10.5)
CM_W = 3.5
picture(s5, "fig_confusion.png", 0.4, 3.45, width=CM_W)
caption(s5, 0.4, 3.45 + CM_W / 1.0758 + 0.03, 6.3,
        "332 held-out samples \u2014 148 TN, 126 TP, 40 FN, 18 FP.", size=10, height=0.3)

textbox(s5, 7.0, 1.3, 2.9, 0.35, [H("Risk", size=13, before=0, after=0)])
textbox(s5, 10.05, 1.3, 2.9, 0.35, [H("Fix", size=13, before=0, after=0)])
pairs = [
    ("62.5%", "in-domain spot check\n(below the 82.5% headline)", "Report both numbers, always"),
    ("46%", "out-of-domain accuracy\n(near chance)", "Add non-portrait training data"),
    ("5\u20136 s", "real end-to-end latency\n(not the 564 ms figure)", "FastAPI + ONNX in v2"),
]
for k, (num, sub, fix) in enumerate(pairs):
    y = 1.7 + k * 1.65
    tile(s5, 7.0, y, 2.9, 1.5, [
        Line(num, size=22, bold=True, color=ORANGE, after=2, align=PP_ALIGN.CENTER),
        Line(sub, size=11, color=SLATE, after=0, align=PP_ALIGN.CENTER),
    ], TILE_ORANGE, ORANGE, anchor=MSO_ANCHOR.MIDDLE)
    tile(s5, 10.05, y, 2.9, 1.5, [
        Line(fix, size=13, bold=True, color=GREEN, after=0, align=PP_ALIGN.CENTER),
    ], TILE_GREEN, GREEN, anchor=MSO_ANCHOR.MIDDLE)
    arrow(s5, 9.92, y + 0.75, 10.05, y + 0.75, GREY, 1.25)

# ============================================= slide 6: novelty / uniqueness
s6 = slides[5]
brand(s6, 146)
clear_body(s6, 144)
place(by_id(s6, 144), 0, 0, 0.01, 0.01)

textbox(s6, 0.4, 1.3, 12.5, 0.6, [
    H("One backbone, five lenses, one score \u2014 not seven black boxes guessing alone.",
      size=15, before=0, after=0),
])
rule(s6, 0.4, 1.85, 1.1, BLUE)
picture(s6, "real_gradcam_indomain.png", 0.4, 2.15, width=5.6)
caption(s6, 0.4, 2.15 + 5.6 / 1.8318 + 0.03, 5.6,
        "Real Grad-CAM output \u2014 correctly flagged AI-GENERATED, risk 0.947.",
        size=10.5, height=0.4)
chip(s6, 0.4, 5.7, 2.2, 0.4, "4.9\u00d7 faster", fill=TILE_VIOLET, edge=VIOLET, size=11.5)
chip(s6, 2.75, 5.7, 3.2, 0.4, "Explains every verdict", fill=TILE_VIOLET, edge=VIOLET, size=11.5)

textbox(s6, 6.95, 2.15, 5.9, 0.32, [H("Who benefits", size=13, before=0, after=0)])
badge_grid(s6, 6.95, 2.55, 5.9,
           ["Journalists", "Fact-checkers", "Platform moderators", "Cyber-fraud cells", "Citizens"],
           TILE_BLUE, BLUE)

textbox(s6, 6.95, 3.75, 5.9, 0.32, [H("Benefits", size=13, before=0, after=0)])
benefits = [
    (TILE_BLUE, BLUE, "Social", "Less misinformation"),
    (TILE_GREEN, GREEN, "Economic", "Zero GPU cost"),
    (TILE_ORANGE, ORANGE, "Environmental", "No GPU cluster"),
    (TILE_VIOLET, VIOLET, "Strategic", "Explainable, not a black box"),
]
for i, (fill, edge, label, sub) in enumerate(benefits):
    bx = 6.95 + (i % 2) * 3.0
    by = 4.15 + (i // 2) * 1.15
    tile(s6, bx, by, 2.85, 1.0, [
        Line(label, size=12.5, bold=True, color=NAVY, after=2, align=PP_ALIGN.CENTER),
        Line(sub, size=11, color=SLATE, after=0, align=PP_ALIGN.CENTER),
    ], fill, edge, anchor=MSO_ANCHOR.MIDDLE)

# ============================================ slide 7: research & references
s7 = slides[6]
brand(s7, 157)
clear_body(s7, 155)
place(by_id(s7, 155), 0, 0, 0.01, 0.01)

textbox(s7, 0.4, 1.5, 6.3, 5.3, [H("Research and reference work", before=0, after=6)] + [
    B(r, size=11, after=9) for r in [
        "iProov survey, Feb 2025 \u2014 60% confident, 0.1% accurate at spotting deepfakes.",
        "FBI IC3, 2025 Report \u2014 $893M AI-enabled fraud losses.",
        "R\u00f6ssler et al., FaceForensics++, ICCV 2019.",
        "Oquab et al., DINOv2, arXiv:2304.07193, 2023.",
        "Tan & Le, EfficientNetV2, ICML 2021.",
        "Baevski et al., wav2vec 2.0, NeurIPS 2020.",
        "Eval data: docs/pitch/assets/*.json (this repository).",
        "Repository and live demo: [repository link]",
    ]
])
tile(s7, 0.4, 4.55, 6.3, 0.85, [
    Line("Try it now", size=13, bold=True, color=NAVY, after=2),
    Line("Live Gradio demo + full source in this repository", size=10.5, color=SLATE, after=0),
], TILE_GREEN, GREEN, anchor=MSO_ANCHOR.MIDDLE)

textbox(s7, 7.1, 1.5, 5.85, 0.4, [H("How ProofyX compares", size=14, before=0, after=0)])
rows = [
    ["Capability", "Single-signal\nface detectors", "Cloud-only\ndeepfake APIs", "Manual\nfact-check review", "ProofyX"],
    ["Multi-signal fusion (texture+freq+artifact)", "X", "partial", "n/a", "\u2713"],
    ["Explainable (Grad-CAM per verdict)", "X", "X", "n/a", "\u2713"],
    ["Runs CPU-only, no cloud cost", "varies", "X", "\u2713", "\u2713"],
    ["Image + video + audio in one tool", "X", "partial", "\u2713", "\u2713"],
    ["Reports out-of-domain uncertainty", "X", "X", "n/a", "\u2713"],
]
tbl = s7.shapes.add_table(len(rows), 5, Inches(7.1), Inches(2.0), Inches(5.85), Inches(3.6)).table
for c, wdt in enumerate([1.95, 1.15, 1.05, 1.1, 0.6]):
    tbl.columns[c].width = Inches(wdt)
for r, row in enumerate(rows):
    tbl.rows[r].height = Inches(0.75 if r == 0 else 0.58)
    for c, val in enumerate(row):
        cell = tbl.cell(r, c)
        cell.text = val
        cell.margin_left = cell.margin_right = Inches(0.05)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            for run in p.runs:
                run.font.size = Pt(10.5 if r else 11)
                run.font.name = "Arial"
                run.font.bold = (r == 0) or (c == 4)
                run.font.color.rgb = WHITE if r == 0 else (GREEN if (c == 4 and val == "\u2713") else INK)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if r == 0 else (TILE_GREEN if c == 4 else (WHITE if r % 2 else TILE_BLUE))
caption(s7, 7.1, 5.68, 5.85,
        "Categories are generic (no named competitor product verified); ProofyX cells "
        "from this repository's own eval results.", size=10, height=0.5)

prs.save(str(OUT))
print("saved", OUT, "slides:", len(prs.slides))
