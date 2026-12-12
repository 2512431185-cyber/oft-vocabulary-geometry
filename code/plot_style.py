"""Shared vector-PDF style. ReportLab + PDFium, no environment mutation.
Set OFT_FIGURE_FONT=/path/to/Times-compatible.ttf to override the system font.
"""
from pathlib import Path
import math
import os
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, Color, black, white
import pypdfium2 as pdfium
from summarize import ROOT, load_data

FIG_DIR = ROOT / "paper" / "figures"
FONT_PATH = Path(os.environ.get("OFT_FIGURE_FONT", "C:/Windows/Fonts/times.ttf"))
if not FONT_PATH.is_file():
    raise FileNotFoundError("Set OFT_FIGURE_FONT to an existing Times-compatible TTF font")
pdfmetrics.registerFont(TTFont("PaperTimes", str(FONT_PATH)))
FONT = "PaperTimes"
BLUE = HexColor("#0072B2")
ORANGE = HexColor("#D55E00")
GREEN = HexColor("#009E73")
GRAY = HexColor("#4B4B4B")
GRID = HexColor("#DFDFDF")


def text(c, x, y, value, size=9.5, align="center", color=black):
    c.setFont(FONT, size)
    c.setFillColor(color)
    {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}[align](x, y, str(value))


def marker(c, x, y, shape="circle", color=BLUE, size=3.2, filled=True):
    c.setLineWidth(1.1)
    c.setStrokeColor(color)
    c.setFillColor(color if filled else white)
    if shape == "circle":
        c.circle(x, y, size, stroke=1, fill=1)
    elif shape == "square":
        c.rect(x-size, y-size, 2*size, 2*size, stroke=1, fill=1)
    elif shape == "triangle":
        p = c.beginPath()
        p.moveTo(x, y+size*1.2)
        p.lineTo(x-size*1.15, y-size)
        p.lineTo(x+size*1.15, y-size)
        p.close()
        c.drawPath(p, stroke=1, fill=1)
    elif shape == "diamond":
        p = c.beginPath()
        p.moveTo(x, y+size*1.25)
        p.lineTo(x+size, y)
        p.lineTo(x, y-size*1.25)
        p.lineTo(x-size, y)
        p.close()
        c.drawPath(p, stroke=1, fill=1)


class Axes:
    def __init__(self, c, box, xlim, ylim):
        self.c, self.left, self.bottom, self.width, self.height = c, *box
        self.xlim, self.ylim = xlim, ylim

    def px(self, v):
        return self.left + (v-self.xlim[0]) / (self.xlim[1]-self.xlim[0]) * self.width

    def py(self, v):
        return self.bottom + (v-self.ylim[0]) / (self.ylim[1]-self.ylim[0]) * self.height

    def axes(self, xticks, yticks, xlabel, ylabel, xlabels=None, show_xlabels=True):
        c = self.c
        c.setLineWidth(.35)
        for val in yticks:
            c.setStrokeColor(GRID)
            y = self.py(val)
            c.line(self.left, y, self.left+self.width, y)
            text(c, self.left-6, y-3, val, 9, "right")
        c.setStrokeColor(black)
        c.setLineWidth(.65)
        c.line(self.left, self.bottom, self.left, self.bottom+self.height)
        c.line(self.left, self.bottom, self.left+self.width, self.bottom)
        for i, val in enumerate(xticks):
            x = self.px(val)
            c.line(x, self.bottom, x, self.bottom-3)
            if show_xlabels:
                text(c, x, self.bottom-14, xlabels[i] if xlabels else val, 9)
        if xlabel:
            text(c, self.left+self.width/2, self.bottom-31, xlabel, 9.5)
        if ylabel:
            c.saveState()
            c.translate(10, self.bottom+self.height/2)
            c.rotate(90)
            text(c, 0, 0, ylabel, 9.5)
            c.restoreState()

    def series(self, xs, ys, color=BLUE, shape="circle", size=3.1, filled=True, dash=None):
        c = self.c
        c.setLineWidth(1.25)
        c.setStrokeColor(color)
        c.setDash(dash or [])
        p = c.beginPath()
        for i, (x, y) in enumerate(zip(xs, ys)):
            (p.moveTo if i == 0 else p.lineTo)(self.px(x), self.py(y))
        c.drawPath(p)
        c.setDash([])
        for x, y in zip(xs, ys):
            marker(c, self.px(x), self.py(y), shape, color, size, filled)


def legend_row(c, x, y, label, color, shape, filled=True, size=3.1, dash=None):
    c.setStrokeColor(color)
    c.setLineWidth(1.25)
    c.setDash(dash or [])
    c.line(x, y+3, x+16, y+3)
    c.setDash([])
    marker(c, x+8, y+3, shape, color, size, filled)
    text(c, x+23, y, label, 9.5, "left")


def new_canvas(name, width=240, height=210):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    target = FIG_DIR / (name + ".pdf")
    c = canvas.Canvas(str(target), pagesize=(width, height), pageCompression=1, invariant=1,
                      initialFontName=FONT, initialFontSize=9.5)
    c.setTitle(name.replace("_", " "))
    c.setAuthor("OFT condition-summary analysis")
    return c


def save(c, name):
    c.showPage()
    c.save()
    pdf = pdfium.PdfDocument(str(FIG_DIR / (name + ".pdf")))
    page = pdf[0]
    pil = page.render(scale=300/72).to_pil()
    pil.save(FIG_DIR / (name + ".png"), dpi=(300, 300))
    page.close()
    pdf.close()
    print("Saved", name + ".pdf", "and 300-DPI PNG preview")
