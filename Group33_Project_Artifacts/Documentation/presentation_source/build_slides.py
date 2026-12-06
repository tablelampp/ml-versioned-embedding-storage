"""Builds Presentation_Slides.pptx on the Slidesgo "Elegant and Clean Case Report" template.

Text and script come from slides_content.js, measured values from slides_data.json (exported
from Experimental_Results/processed). Charts are native PowerPoint charts, diagrams are the slide
versions from Source_Code/plots/make_diagrams.py, and icons are the template's own editable line
icons (icons/template_icons.xml).

Usage: python3 build_slides.py [output.pptx]
Needs python-pptx and Node.js (to read slides_content.js).
"""
import copy
import json
import math
import os
import subprocess
import sys
import uuid

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_MARK
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
TEMPLATE = os.path.join(HERE, "template", "slidesgo_elegant_clean_case_report.pptx")
FIG = os.path.join(ROOT, "Experimental_Results", "figures")
ICONS = os.path.join(HERE, "icons")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Presentation_Slides.pptx")

# Colours. The template's navy stays the identity colour for titles, bars and dividers.
# Results carry one colour per kind: slate for published values, steel blue (or navy next
# to teal) for our reproductions, teal for our own results. Coral and ochre mark the
# comparisons and limitations that matter most. The *_TEXT shades keep text at 4.5:1 or more.
NAVY, CHARCOAL, PAPER = "092F53", "172B36", "EBEBEB"
STEEL, STEEL_TEXT, LIGHT_STEEL = "3F78A5", "356690", "9DBBD5"
TEAL, TEAL_TEXT = "2E7774", "276663"
SLATE, SLATE_TEXT, LIGHT_SLATE, PALE_SLATE = "6E7B85", "56636D", "A3ADB5", "C3CBD1"
CORAL, CORAL_TEXT, OCHRE = "B9563D", "A84A33", "916017"
SOFT_GRAY, LIGHT_GRAY, RULE = "F1F4F6", "D7DDE0", "B9C3CC"
MUTED, GRID = "4A5F75", "C8CED3"
WHITE, PALE_TEXT, PALE_TEAL, GOLD = "FFFFFF", "D7DDE0", "8ED6DE", "E3B55E"
HEAD, BODY = "DM Serif Text", "Arimo"
TITLE_SIZE = 25

# Content area inside the frame of each layout, as (left, right, top, bottom) in inches
FRAMES = {
    "right": (0.89, 9.0, 1.3, 5.25),
    "left": (1.0, 9.45, 1.3, 5.2),
    "top": (0.89, 9.45, 1.35, 5.2),
    "bottom": (0.89, 9.45, 1.3, 4.88),
}
LAYOUT_FRAME = {
    "TITLE_AND_BODY": "right", "CUSTOM_8": "right", "BLANK_1_1_1_1": "right", "BLANK_1_1_1_1_1_1_1_1": "right",
    "TITLE_AND_TWO_COLUMNS": "left", "TITLE_AND_BODY_1": "left", "TITLE_ONLY_2": "left",
    "TITLE_ONLY": "top", "CUSTOM_6": "top", "BLANK_1_1_1_1_1_1_1": "top",
    "TITLE_ONLY_1": "bottom", "CUSTOM_7": "bottom",
}
# Where the slide number goes, inside the navy bar of each layout (x, y, w, alignment)
NUMBER_SPOT = {
    "TITLE_AND_BODY": (9.22, 0.18, 0.78, "c"), "CUSTOM_8": (9.22, 0.18, 0.78, "c"),
    "BLANK_1_1_1_1_1_1_1_1": (9.22, 0.18, 0.78, "c"), "BLANK_1_1_1_1": (9.22, 5.1, 0.78, "c"),
    "TITLE_AND_TWO_COLUMNS": (0.0, 5.1, 0.78, "c"), "TITLE_AND_BODY_1": (0.0, 5.1, 0.78, "c"), "TITLE_ONLY_2": (0.0, 5.1, 0.78, "c"),
    "TITLE_ONLY": (0.45, 0.14, 1.0, "l"), "CUSTOM_6": (0.45, 0.14, 1.0, "l"), "BLANK_1_1_1_1_1_1_1": (0.45, 0.14, 1.0, "l"),
    "TITLE_ONLY_1": (8.45, 5.18, 1.0, "r"), "CUSTOM_7": (8.45, 5.18, 1.0, "r"),
}


# Reads SPEAKERS and SLIDES from slides_content.js through Node
def load_content():
    out = subprocess.check_output(["node", "-p", "JSON.stringify(require('./slides_content.js'))"], cwd=HERE)
    content = json.loads(out)
    return content["SPEAKERS"], content["SLIDES"]


# Rounds half up, like JavaScript's Math.round
def js_round(x):
    return math.floor(x + 0.5)


# Formats a number the way JavaScript's String() does for the values used here
def js_str(x):
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


DATA = json.load(open(os.path.join(HERE, "slides_data.json")))
KEY = DATA["key"]
EXP1 = DATA["exp1"]
# Measured values the script and the slides quote, formatted as the script shows them
VALUES = {
    "e1_block_4k": EXP1["one_range"]["4096"], "e1_block_1m": EXP1["one_range"]["1048576"],
    "e1_user_4k": EXP1["by_user"]["4096"], "e1_user_64k": "%.1f" % EXP1["by_user"]["65536"],
    "e1_rand_4k": "%.1f" % EXP1["scattered"]["4096"],
    "e2_parquet_10k": js_round(KEY["exp2_parquet_ms_10000"]), "e2_flat_10k": "%.2f" % KEY["exp2_flat_ms_10000"], "e2_speedup": KEY["exp2_speedup_10000"],
    "e3_delta": js_round(KEY["exp3_L256_new1_bullion_delta"]), "e3_zstd": js_round(KEY["exp3_L256_new1_plain_zstd"]),
    "e3_delta_zstd": js_round(KEY["exp3_L256_new1_bullion_delta_zstd"]), "e3_gain": KEY["exp3_L256_new1_gain"],
    "e4_tensors": KEY["exp4_cross_tensors"], "e4_models": KEY["exp4_models"],
    "e4_zstd": KEY["exp4_ratio_zstd"], "e4_elf": KEY["exp4_ratio_elf"], "e4_ns": KEY["exp4_ratio_neurstore"],
    "e4_share0": KEY["exp4_share_0_neurstore"], "e4_share100": KEY["exp4_share_100_neurstore"],
    "e4_flex_bits": KEY["exp4_flex_mean_saved_bits_per_tensor"],
    "e5_fp16_zstd": KEY["exp5_light_FP16_fixed_zstd_bits"], "e5_light": KEY["exp5_light_FP16_dq_zstd_bits_rms"],
    "e5_medium": KEY["exp5_medium_FP16_dq_zstd_bits_rms"], "e5_heavy": KEY["exp5_heavy_FP16_dq_zstd_bits_rms"],
    "e5_saving": KEY["exp5_light_FP16_dq_saving_vs_fixed_pct"],
    "e5_chain4_avg": KEY["exp5_chain_light_4_mean_bits_zstd"], "e5_chain4_read": js_round(KEY["exp5_chain_light_4_read_bits_worst"]),
}
VALUES = {k: js_str(v) for k, v in VALUES.items()}


# Replaces each {key} in a script with its measured value; unknown keys are an error
def fill(text):
    out, i = [], 0
    while True:
        j = text.find("{", i)
        if j < 0:
            return "".join(out) + text[i:]
        k = text.index("}", j)
        key = text[j + 1:k]
        if key not in VALUES:
            raise KeyError("unknown value " + key)
        out += [text[i:j], VALUES[key]]
        i = k + 1


# Converts a hex string to an RGBColor
def rgb(hex_color):
    return RGBColor.from_string(hex_color)


# Text

# Sets font, size, colour, weight, slant and letter spacing of one text run
def style_run(run, size=12, color=CHARCOAL, font=BODY, bold=False, italic=False, spacing=None):
    f = run.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font
    f.color.rgb = rgb(color)
    if spacing is not None:
        run._r.get_or_add_rPr().set("spc", str(spacing))


# Gives a paragraph a hanging-indent bullet in the given colour
def set_bullet(paragraph, color=NAVY, indent=0.17):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(indent))))
    pPr.set("indent", str(-Emu(Inches(indent))))
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


# Adds a text box. paras is a string or a list of paragraphs; a paragraph is a string, a list of
# (text, options) runs, or a dict with "runs" and paragraph options
def text(slide, x, y, w, h, paras, size=12, color=CHARCOAL, font=BODY, bold=False, italic=False,
         align="l", anchor="t", spacing=None, after=0, line=None, name=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str):
        paras = [paras]
    base = dict(size=size, color=color, font=font, bold=bold, italic=italic, spacing=spacing)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        opts = {}
        if isinstance(para, dict):
            opts, para = para, para["runs"]
        if isinstance(para, str):
            para = [(para, {})]
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[opts.get("align", align)]
        p.space_after = Pt(opts.get("after", after))
        if line or opts.get("line"):
            p.line_spacing = opts.get("line", line)
        if opts.get("bullet"):
            set_bullet(p)
        for t, run_opts in para:
            r = p.add_run()
            r.text = t
            style_run(r, **dict(base, **run_opts))
    return box


# Fills the layout's title placeholder and lets it shrink rather than overflow
def set_title(slide, title, size=TITLE_SIZE):
    ph = slide.shapes.title
    ph.text_frame.text = title
    for r in ph.text_frame.paragraphs[0].runs:
        r.font.size = Pt(size)
    # Switches on shrink-to-fit so a substituted, wider font cannot spill
    bodyPr = ph.text_frame._txBody.find(qn("a:bodyPr"))
    for child in list(bodyPr):
        if child.tag in (qn("a:noAutofit"), qn("a:spAutoFit"), qn("a:normAutofit")):
            bodyPr.remove(child)
    etree.SubElement(bodyPr, qn("a:normAutofit"))


# Fills a layout placeholder with paragraphs of (text, options) runs, keeping its position and style
def fill_placeholder(slide, idx, paras, **kw):
    ph = slide.placeholders[idx]
    tf = ph.text_frame
    tf.text = ""
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(para, str):
            para = [(para, {})]
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", "0")
        pPr.set("indent", "0")
        for t, run_opts in para:
            r = p.add_run()
            r.text = t
            for key, value in dict(kw, **run_opts).items():
                if key == "size":
                    r.font.size = Pt(value)
                elif key == "color":
                    r.font.color.rgb = rgb(value)
                elif key == "bold":
                    r.font.bold = value
                elif key == "font":
                    r.font.name = value
    return ph


# Removes every layout placeholder except the indices in keep
def drop_placeholders(slide, keep=()):
    for ph in list(slide.placeholders):
        if ph.placeholder_format.idx not in keep:
            ph._element.getparent().remove(ph._element)


# Shapes

# Removes the theme style reference, so no theme shadow or colour applies to the shape
def plain(shape):
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    return shape


# Adds a rectangle with an optional outline and fill
def rect(slide, x, y, w, h, line=NAVY, fill_color=None, width=0.75, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if fill_color:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill_color)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(width)
    else:
        s.line.fill.background()
    return plain(s)


# Adds a circle of diameter d
def oval(slide, x, y, d, line=NAVY, width=0.75, fill_color=None):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    if fill_color:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill_color)
    else:
        s.fill.background()
    s.line.color.rgb = rgb(line)
    s.line.width = Pt(width)
    return plain(s)


# Adds a horizontal rule
def hline(slide, x1, x2, y, color=RULE, width=0.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    return plain(c)


# Adds a vertical rule
def vline(slide, x, y1, y2, color=RULE, width=0.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y1), Inches(x), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    return plain(c)


# Draws the template's motif, two overlapping circles
def rings(slide, x, y, color=PAPER):
    oval(slide, x, y, 0.3, line=color)
    oval(slide, x + 0.13, y, 0.3, line=color)


# Adds a picture with alt text
def picture(slide, path, x, y, w=None, h=None, alt=""):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


# Provenance labels: a thin outline and small capitals in the colour of each kind of result
TAG_STYLE = {"PUBLISHED": (SLATE, SLATE_TEXT), "REPRODUCED": (STEEL, STEEL_TEXT), "OURS": (TEAL, TEAL_TEXT)}
TAG_W, TAG_H = 1.02, 0.22


# Draws a PUBLISHED, REPRODUCED or OURS label as a thin outline with small capitals
def tag(slide, label, x, y, w=TAG_W):
    line, ink = TAG_STYLE[label]
    rect(slide, x, y, w, TAG_H, line=line, width=0.75, name="tag " + label)
    text(slide, x, y, w, TAG_H, label, size=8, color=ink, bold=True, align="c", anchor="m", spacing=80)


# Writes the italic setup note beside a tag
def setup_note(slide, x, y, w, note):
    text(slide, x, y, w, TAG_H, note, size=10, color=MUTED, italic=True, anchor="m")


# Writes a bold chart caption
def caption(slide, x, y, w, words):
    text(slide, x, y, w, 0.26, words, size=11, bold=True, anchor="m")


# Adds a lightly shaded area for the takeaways next to a chart or diagram
def panel(slide, x, y, w, h, name):
    return rect(slide, x, y, w, h, line=None, fill_color=SOFT_GRAY, name=name)


ICON_XML = etree.parse(os.path.join(ICONS, "template_icons.xml")).getroot()


# Places one of the template's line icons, recoloured and centred in a size x size square
def icon(slide, name, x, y, alt, size=0.42, color=NAVY):
    el = copy.deepcopy(ICON_XML.find("icon[@name='%s']" % name)[0])
    for clr in el.iter(qn("a:srgbClr")):
        clr.set("val", color)
    sp_pr = el.find(qn("p:grpSpPr")) if el.tag == qn("p:grpSp") else el.find(qn("p:spPr"))
    xfrm = sp_pr.find(qn("a:xfrm"))
    off, ext = xfrm.find(qn("a:off")), xfrm.find(qn("a:ext"))
    w0, h0 = int(ext.get("cx")), int(ext.get("cy"))
    scale = Inches(size) / max(w0, h0)
    w1, h1 = int(w0 * scale), int(h0 * scale)
    off.set("x", str(int(Inches(x) + (Inches(size) - w1) / 2)))
    off.set("y", str(int(Inches(y) + (Inches(size) - h1) / 2)))
    ext.set("cx", str(w1))
    ext.set("cy", str(h1))
    next_id = slide.shapes._next_shape_id
    for k, c_nv_pr in enumerate(el.iter(qn("p:cNvPr"))):
        c_nv_pr.set("id", str(next_id + k))
        if k == 0:
            c_nv_pr.set("name", "icon " + name)
            c_nv_pr.set("descr", alt)
    slide.shapes._spTree.append(el)


# Writes a large number with its label underneath
def stat(slide, x, y, w, value, label, color=NAVY, size=28, label_h=0.55):
    text(slide, x, y, w, 0.55, value, size=size, color=color, font=HEAD, anchor="b")
    text(slide, x, y + 0.6, w, label_h, label, size=11)


# Charts

# Gives a chart element no fill and no outline, creating its spPr if needed
def no_fill(parent, tag_name, before=None):
    spPr = parent.find(qn(tag_name))
    if spPr is None:
        spPr = etree.Element(qn(tag_name))
        if before is not None and parent.find(qn(before)) is not None:
            parent.find(qn(before)).addprevious(spPr)
        else:
            parent.append(spPr)
    for child in list(spPr):
        spPr.remove(child)
    etree.SubElement(spPr, qn("a:noFill"))
    ln = etree.SubElement(spPr, qn("a:ln"))
    etree.SubElement(ln, qn("a:noFill"))


# Sets an axis title in small muted text
def style_axis_title(axis, title):
    axis.has_title = True
    tf = axis.axis_title.text_frame
    tf.text = title
    for r in tf.paragraphs[0].runs:
        style_run(r, size=9.5, color=MUTED)


# Adds a native bar or line chart with the deck's styling: fixed value axis, optional log scale, data
# labels, legend, per-series colours, dashed series and square markers
def chart(slide, kind, x, y, w, h, categories, series, colors, vmin, vmax, major, value_title,
          category_title=None, number_format="0", labels=None, legend=True, gap=60, log=False, alt="",
          dashed=(), squares=()):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    chart_type = XL_CHART_TYPE.COLUMN_CLUSTERED if kind == "bar" else XL_CHART_TYPE.LINE_MARKERS
    frame = slide.shapes.add_chart(chart_type, Inches(x), Inches(y), Inches(w), Inches(h), data)
    frame._element.nvGraphicFramePr.cNvPr.set("descr", alt)
    ch = frame.chart
    ch.has_title = False
    ch.font.name, ch.font.size = BODY, Pt(9.5)
    ch.font.color.rgb = rgb(CHARCOAL)

    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = vmin, vmax, major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(GRID)
    va.major_gridlines.format.line.width = Pt(0.5)
    va.format.line.fill.background()
    va.major_tick_mark = XL_TICK_MARK.NONE
    va.tick_labels.font.size = Pt(9.5)
    va.tick_labels.font.color.rgb = rgb(MUTED)
    va.tick_labels.number_format = number_format
    va.tick_labels.number_format_is_linked = False
    style_axis_title(va, value_title)
    if log:
        scaling = va._element.find(qn("c:scaling"))
        log_base = etree.Element(qn("c:logBase"))
        log_base.set("val", "10")
        scaling.insert(0, log_base)

    ca = ch.category_axis
    ca.format.line.color.rgb = rgb(SLATE)
    ca.format.line.width = Pt(0.75)
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.has_major_gridlines = False
    ca.tick_labels.font.size = Pt(9.5)
    ca.tick_labels.font.color.rgb = rgb(CHARCOAL)
    if category_title:
        style_axis_title(ca, category_title)

    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(9.5)
        ch.legend.font.color.rgb = rgb(CHARCOAL)

    plot = ch.plots[0]
    if kind == "bar":
        plot.gap_width = gap
        plot.overlap = -8 if len(series) > 1 else 0
        plot.vary_by_categories = False
        for s, c in zip(plot.series, colors):
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = rgb(c)
            s.format.line.fill.background()
            s.invert_if_negative = False
    else:
        for i, (s, c) in enumerate(zip(plot.series, colors)):
            s.smooth = False
            s.format.line.color.rgb = rgb(c)
            s.format.line.width = Pt(2.25)
            if i in dashed:
                s.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            s.marker.style = XL_MARKER_STYLE.SQUARE if i in squares else XL_MARKER_STYLE.CIRCLE
            s.marker.size = 7
            s.marker.format.fill.solid()
            s.marker.format.fill.fore_color.rgb = rgb(c)
            s.marker.format.line.color.rgb = rgb(c)
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = labels.get("format", "0.0")
        dl.number_format_is_linked = False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size = Pt(labels.get("size", 9))
        dl.font.color.rgb = rgb(CHARCOAL)

    # Transparent chart and plot area, so the paper texture shows through
    no_fill(ch._chartSpace, "c:spPr", before="c:txPr")
    plot_area = ch._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    no_fill(plot_area, "c:spPr", before="c:extLst")
    return ch


# Table

TABLE_NO_STYLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"


# Adds a ruled table: navy rules above and below, light rules between rows, no vertical lines
def table(slide, x, y, col_widths, row_h, rows, header_size=13, size=11, bold_col=None):
    n_rows, n_cols = len(rows), len(rows[0])
    frame = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(sum(col_widths)), Inches(row_h * n_rows))
    tbl = frame.table
    tbl.first_row, tbl.horz_banding = True, False
    tbl._tbl.tblPr.find(qn("a:tableStyleId")).text = TABLE_NO_STYLE
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)

    # Adds one cell border line, with no fill when color is None
    def border(tcPr, side, color, width):
        ln = etree.SubElement(tcPr, qn(side), w=str(width), cap="flat", cmpd="sng")
        if color:
            etree.SubElement(etree.SubElement(ln, qn("a:solidFill")), qn("a:srgbClr")).set("val", color)
        else:
            etree.SubElement(ln, qn("a:noFill"))

    for r in range(n_rows):
        tbl.rows[r].height = Inches(row_h)
        for c in range(n_cols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            tf.paragraphs[0].text = ""
            run = tf.paragraphs[0].add_run()
            run.text = rows[r][c]
            if r == 0:
                style_run(run, size=header_size, font=HEAD, color=NAVY)
            else:
                style_run(run, size=size, bold=(c == bold_col))
            tcPr = cell._tc.get_or_add_tcPr()
            for child in list(tcPr):
                tcPr.remove(child)
            border(tcPr, "a:lnL", None, 0)
            border(tcPr, "a:lnR", None, 0)
            border(tcPr, "a:lnT", NAVY if r == 0 else (NAVY if r == 1 else RULE), 12700 if r <= 1 else 6350)
            border(tcPr, "a:lnB", NAVY if r in (0, n_rows - 1) else RULE, 12700 if r in (0, n_rows - 1) else 6350)
            if r == 0:
                etree.SubElement(etree.SubElement(tcPr, qn("a:solidFill")), qn("a:srgbClr")).set("val", LIGHT_GRAY)
            else:
                etree.SubElement(tcPr, qn("a:noFill"))
    return tbl


# Slides

# Holds the presentation built on the template and tracks its sections
class Deck:
    # Opens the template and removes its sample slides, keeping layouts, theme and fonts
    def __init__(self, speakers):
        self.prs = Presentation(TEMPLATE)
        lst = self.prs.slides._sldIdLst
        for sid in list(lst):
            self.prs.part.drop_rel(sid.rId)
            lst.remove(sid)
        self.layouts = {l.name: l for l in self.prs.slide_masters[0].slide_layouts}
        self.speakers = speakers
        self.sections = []

    # Adds a slide on a layout with speaker notes, and files it under its section
    def add(self, spec, layout, keep=(0,)):
        slide = self.prs.slides.add_slide(self.layouts[layout])
        drop_placeholders(slide, keep)
        if spec["script"]:
            notes = "SPEAKER: %s  (about %d seconds)\n\n%s" % (self.speakers[spec["speaker"]], spec["seconds"], fill(spec["script"]))
        else:
            notes = "SPEAKER: %s  (not narrated)\n\n%s" % (self.speakers[spec["speaker"]], spec["cue"])
        slide.notes_slide.notes_text_frame.text = notes
        if not self.sections or self.sections[-1][0] != spec["section"]:
            self.sections.append((spec["section"], []))
        self.sections[-1][1].append(slide.slide_id)
        return slide

    # Adds a content slide with its title and slide number; returns the slide and its content area
    def content(self, spec, layout):
        slide = self.add(spec, layout)
        set_title(slide, spec["title"])
        x, y, w, align = NUMBER_SPOT[layout]
        text(slide, x, y, w, 0.3, str(len(self.prs.slides)), size=10, color=WHITE, align=align, anchor="m", name="slide number")
        return slide, FRAMES[LAYOUT_FRAME[layout]]

    # Writes the sections and saves the file
    def save(self, path):
        self._write_sections()
        self.prs.save(path)

    # Writes PowerPoint's section list (p14:sectionLst) so the slides are grouped by section
    def _write_sections(self):
        p14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
        pres = self.prs.part._element
        ext_lst = pres.find(qn("p:extLst"))
        if ext_lst is None:
            ext_lst = etree.SubElement(pres, qn("p:extLst"))
        ext = etree.SubElement(ext_lst, qn("p:ext"), uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
        sec_lst = etree.SubElement(ext, "{%s}sectionLst" % p14, nsmap={"p14": p14})
        for name, ids in self.sections:
            sec = etree.SubElement(sec_lst, "{%s}section" % p14, name=name, id="{%s}" % str(uuid.uuid5(uuid.NAMESPACE_URL, name)).upper())
            ids_el = etree.SubElement(sec, "{%s}sldIdLst" % p14)
            for i in ids:
                etree.SubElement(ids_el, "{%s}sldId" % p14, id=str(i))


# Title slide: deck title, subtitle, presenters and course line
def slide_title(deck, spec):
    s = deck.add(spec, "TITLE", keep=(0,))
    title = fill_placeholder(s, 0, spec["title"])
    title.left, title.top, title.width, title.height = Inches(0.78), Inches(0.95), Inches(7.6), Inches(1.75)
    tf = title.text_frame
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    for r in tf.paragraphs[0].runs:
        r.font.size = Pt(42)
    text(s, 0.89, 2.75, 7.4, 0.4, "Reproducing Bullion and NeurStore, and extending them to versioned embeddings", size=14)
    hline(s, -0.31, 10.51, 3.447, color=NAVY)
    text(s, 2.2, 3.65, 7.0, 0.32, "   |   ".join(deck.speakers), size=11.5, align="r")
    text(s, 2.2, 4.0, 7.0, 0.3, "Group 33  |  COMPSCI 4411/9538  |  Databases II (Advanced Databases)", size=10.5, color=MUTED, align="r")


# Contents slide: five numbered sections with description, name and presenter in the template's placeholders
def slide_contents(deck, spec, sections):
    s = deck.add(spec, "BLANK_1", keep=(0, 2, 3, 4, 5, 6, 1, 8, 9, 13, 14))
    set_title(s, spec["title"])
    number_ph = [2, 4, 6, 3, 5]
    label_ph = [1, 8, 9, 13, 14]
    for k, (number, title, speaker, description) in enumerate(sections):
        num = fill_placeholder(s, number_ph[k], number, color=OCHRE)
        left, top, width, height = num.left, num.top, num.width, num.height
        if k >= 3:
            top = Inches(3.62)
        num.left, num.top, num.width, num.height = left, top, width, height
        x = Emu(left).inches + 0.1
        y = Emu(top).inches
        text(s, x, y + 0.5, 2.45, 0.36, description + " –", size=10, color=MUTED, anchor="b")
        ph = fill_placeholder(s, label_ph[k], title)
        ph.left, ph.top, ph.width, ph.height = Inches(x - 0.1), Inches(y + 0.86), Inches(2.6), Inches(0.4)
        text(s, x, y + 1.27, 2.45, 0.26, speaker, size=10.5, color=SLATE_TEXT)


# Section divider: number, description, section name and presenter
def slide_divider(deck, spec):
    s = deck.add(spec, "SECTION_HEADER", keep=(0, 2))
    fill_placeholder(s, 2, spec["number"], color=OCHRE)
    text(s, 3.6, 1.78, 5.62, 0.3, spec["description"] + " –", size=15, color=PALE_TEXT, align="r", anchor="b")
    title = fill_placeholder(s, 0, spec["title"], color=WHITE)
    title.left, title.top, title.width, title.height = Inches(3.6), Inches(2.12), Inches(5.62), Inches(1.0)
    for r in title.text_frame.paragraphs[0].runs:
        r.font.size = Pt(46)
    hline(s, -0.31, 10.51, 3.447, color=PAPER)
    text(s, 3.6, 3.62, 5.62, 0.35, deck.speakers[spec["speaker"]], size=14, color=PAPER, align="r")


# Three columns with an icon each: wide tables, deletion by law, tolerance for small errors
def slide_storage(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "CUSTOM_6")
    cols = [
        ("wide_tables", "Very wide tables", "10,000 to 20,000 columns per table; one training job reads less than 10% of them.", "PUBLISHED"),
        ("deletion_law", "Deletion required by law", "Privacy laws require physical deletion. Parquet files are rewritten as a whole: hundreds of petabytes per month at TikTok.", "PUBLISHED"),
        ("approximate", "Approximate numbers are acceptable", "Model weights and embeddings tolerate small errors, so they can be stored in fewer bits.", None),
    ]
    gap = 0.36
    w = (R - L - 2 * gap) / 3
    for i, (ic, head, body, tg) in enumerate(cols):
        x = L + i * (w + gap)
        if i:
            vline(s, x - gap / 2, T + 0.05, B - 0.3)
        icon(s, ic, x, T + 0.08, head, size=0.5)
        if tg:
            tag(s, tg, x + w - TAG_W, T + 0.22)
        text(s, x, T + 0.75, w, 0.78, head, size=17, font=HEAD, color=NAVY, anchor="b")
        hline(s, x, x + 0.6, T + 1.65, color=OCHRE, width=1.5)
        text(s, x, T + 1.85, w, 1.9, body, size=13.5, line=1.1)


# Bullion and NeurStore side by side: authors, venue, ideas and evidence
def slide_papers(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_AND_TWO_COLUMNS")
    papers = [
        ("Bullion", "(Liao et al.)", "CIDR 2025  |  a columnar file format", ["Delete rows in place, not by rewriting files", "Compact encoding for sliding lists of ids", "Flat footer for tables with 10,000+ columns", "Store floats in 16 or 8 bits"], "Evidence: one measured figure; no public code or data"),
        ("NeurStore", "(Xiang et al.)", "PACMMOD 3(6), 2025  |  models in PostgreSQL", ["Split each model into tensors", "Find a similar stored tensor (HNSW index)", "Store only the difference, with a bounded error", "Load models without full decompression"], "Evidence: 800 models, 361 GB, ratio 1.38x; code is public"),
    ]
    gap = 0.5
    w = (R - L - gap) / 2
    vline(s, L + w + gap / 2, T + 0.05, B - 0.05)
    for i, (name, authors, sub, items, ev) in enumerate(papers):
        x = L + i * (w + gap)
        text(s, x, T + 0.02, w - TAG_W - 0.05, 0.5, [[(name, {"size": 24, "font": HEAD, "color": NAVY}), ("  " + authors, {"size": 12, "italic": True, "color": MUTED})]], anchor="b")
        tag(s, "PUBLISHED", x + w - TAG_W, T + 0.2)
        text(s, x, T + 0.6, w, 0.28, sub, size=10.5, color=MUTED)
        hline(s, x, x + w, T + 1.0)
        text(s, x, T + 1.2, w, 2.0, [{"runs": [(t, {})], "bullet": True, "after": 8} for t in items], size=13.5)
        text(s, x, B - 0.55, w, 0.45, ev, size=11, italic=True, color=SLATE_TEXT, anchor="b")


# Plan table of the five experiments and the key to the three provenance tags
def slide_plan(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_AND_BODY")
    rows = [
        ["#", "Tests", "What we built", "Data"],
        ["1", "Bullion: in-place deletion", "Our own columnar format, 5 encodings, real file I/O", "4 million generated rows"],
        ["2", "Bullion: wide-table footer", "Real Parquet files and our own flat footer", "1,000 to 20,000 columns"],
        ["3", "Bullion: sliding lists", "Our own encoder, compared with ZSTD", "8 million generated ids"],
        ["4", "NeurStore: delta quantization", "Authors' compression code + our Python version", "144 models we trained"],
        ["5", "Our extension", "Versions of embeddings stored as differences", "Embeddings from a retrained model"],
    ]
    widths = [0.42, 2.3, 3.29, 2.1]
    table(s, L, T, widths, 0.42, rows, bold_col=1)
    text(s, L, 4.12, 3.0, 0.3, "Every number is labelled:", size=15, font=HEAD, color=NAVY)
    legend = [("PUBLISHED", "taken from a paper"), ("REPRODUCED", "measured by us to test a claim"), ("OURS", "our extension or analysis")]
    for i, (t, d) in enumerate(legend):
        x = L + i * 2.72
        tag(s, t, x, 4.62)
        text(s, x + 1.14, 4.5, 1.5, 0.46, d, size=10.5, anchor="m")


# Deletion diagram, the published 50x claim and the question it raises
def slide_deletion_idea(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_ONLY_1")
    picture(s, os.path.join(FIG, "fig_diagram_deletion.png"), L, T, w=5.65, alt="Full rewrite compared with in-place deletion")
    text(s, L, 4.05, 5.65, 0.75, "Bullion also keeps a deletion vector and updates a tree of checksums, so only changed pages are hashed again.", size=12)
    x, w = 6.8, R - 6.8
    tag(s, "PUBLISHED", x, T)
    text(s, x, T + 0.3, w, 0.55, "up to 50x", size=28, font=HEAD, color=SLATE_TEXT, anchor="b")
    text(s, x, T + 0.9, w, 0.5, "less rewrite I/O when 2% of the rows are deleted", size=11)
    panel(s, x - 0.15, T + 1.6, w + 0.15, B - T - 1.6, "question")
    text(s, x, T + 1.75, w - 0.15, 0.32, "Our question", size=16, font=HEAD, color=TEAL_TEXT)
    text(s, x, T + 2.15, w - 0.15, 1.25, "50 = 1 / 0.02. That needs rewritten pages that hold only deleted rows. When is that true?", size=12, line=1.1)


# Places the provenance tag, setup note and caption above a chart
def chart_header(s, L, T, w, label, note, words):
    tag(s, label, L, T)
    if note:
        setup_note(s, L + TAG_W + 0.15, T, w - TAG_W - 0.15, note)
    caption(s, L, T + 0.32, w, words)


# Rewrite saving by deletion pattern and page size, with the three takeaways
def slide_deletion_result(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_ONLY_2")
    chart_header(s, L, T, 5.7, "REPRODUCED", "Our own implementation, generated table of 4 million rows",
                 "Rewrite saving with 2% of rows deleted (higher is better)")
    cats = ["One block of rows", "Whole users (about 50 rows each)", "Random rows"]
    pick = lambda pb: [EXP1["one_range"][pb], EXP1["by_user"][pb], EXP1["scattered"][pb]]
    chart(s, "bar", L - 0.1, T + 0.62, 5.85, B - T - 0.62, cats,
          [("4 KiB pages", pick("4096")), ("64 KiB pages", pick("65536")), ("1 MiB pages", pick("1048576"))],
          [NAVY, STEEL, LIGHT_STEEL], 0, 55, 10, "less data rewritten (factor)", labels={"format": "0.0"},
          alt="Data reduction factor when 2% of rows are deleted")
    x, w = 6.95, R - 6.95
    panel(s, x, T, w, B - T, "takeaways")
    stat(s, x + 0.2, T + 0.1, w - 0.4, VALUES["e1_block_4k"] + "x", "one block of rows, small pages: the published factor of 50 is an upper limit", label_h=0.62)
    stat(s, x + 0.2, T + 1.38, w - 0.4, VALUES["e1_user_4k"] + "x", "whole users with about 50 rows each: almost every page is still rewritten", label_h=0.62)
    stat(s, x + 0.2, T + 2.66, w - 0.4, VALUES["e1_rand_4k"] + "x", "random rows: no saving", color=CORAL_TEXT, label_h=0.4)


# Footer lookup time against column count on a log axis, Parquet vs flat footer
def slide_footer(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_ONLY")
    chart_header(s, L, T, 5.8, "REPRODUCED", "Real Parquet files; the flat footer is our own design",
                 "Time to find one column in the footer (lower is better)")
    cols = ["{:,}".format(c) for c in DATA["exp2"]["columns"]]
    chart(s, "line", L - 0.1, T + 0.62, 5.95, B - T - 0.62, cols,
          [("Parquet footer (parsed)", DATA["exp2"]["parquet"]), ("Flat footer (ours)", DATA["exp2"]["flat"])],
          [CORAL, TEAL], 0.01, 1000, None, "time to find one column (ms, log scale)", category_title="columns in the file",
          number_format="General", log=True, alt="Time to locate one column for Parquet and for a flat footer",
          dashed=(0,), squares=(0,))
    x, w = 6.95, R - 6.95
    panel(s, x, T, w, B - T, "takeaways")
    text(s, x + 0.2, T + 0.15, w - 0.4, 0.3, "At 10,000 columns", size=15, font=HEAD, color=NAVY)
    stat(s, x + 0.2, T + 0.45, w - 0.4, VALUES["e2_parquet_10k"] + " ms", "Parquet footer (published: 52 ms)", color=CORAL_TEXT, label_h=0.45)
    stat(s, x + 0.2, T + 1.5, w - 0.4, VALUES["e2_flat_10k"] + " ms", "flat footer (published for Bullion: 1.2 ms)", color=TEAL_TEXT, label_h=0.45)
    hline(s, x + 0.2, x + w - 0.2, T + 2.75)
    text(s, x + 0.2, T + 2.9, w - 0.4, 0.85, "about %s times faster; the cost of Parquet grows with every column" % VALUES["e2_speedup"], size=12, bold=True)


# Size reduction of the three list encodings and the extra gain over ZSTD
def slide_sliding_lists(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "CUSTOM_8")
    chart_header(s, L, T, 5.1, "REPRODUCED", "Our own implementation, generated lists of ids",
                 "Size reduction against plain 64-bit ids (higher is better)")
    cats = ["Plain + ZSTD", "Sliding delta only", "Sliding delta + ZSTD"]
    ch = chart(s, "bar", L - 0.1, T + 0.62, 5.2, B - T - 0.62, cats,
               [("Compression ratio", [KEY["exp3_L256_new1_plain_zstd"], KEY["exp3_L256_new1_bullion_delta"], KEY["exp3_L256_new1_bullion_delta_zstd"]])],
               [STEEL], 0, 100, 20, "times smaller than plain 64-bit ids", labels={"format": '0.0"x"'}, legend=False, gap=70,
               alt="Compression ratio of three ways to store sliding lists")
    for point, color in zip(ch.plots[0].series[0].points, [OCHRE, LIGHT_STEEL, STEEL]):
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = rgb(color)
    x, w = 6.2, R - 6.2
    panel(s, x, T, w, B - T, "takeaways")
    text(s, x + 0.2, T + 0.15, w - 0.4, 0.6, "Lists of 256 ids, one new id per row", size=15, font=HEAD, color=NAVY)
    stat(s, x + 0.2, T + 0.75, w - 0.4, VALUES["e3_gain"] + "x", "extra gain of Bullion's encoding over ZSTD alone", color=OCHRE, label_h=0.45)
    hline(s, x + 0.2, x + w - 0.2, T + 1.98)
    text(s, x + 0.2, T + 2.12, w - 0.4, 1.75, [
        {"runs": [('The paper says "substantial savings" and gives no number.', {})], "bullet": True, "after": 6},
        {"runs": [("True against uncompressed lists; small against lists that are already compressed.", {})], "bullet": True},
    ], size=12)


# NeurStore save-path diagram with the model count and the cross-check result
def slide_neurstore_idea(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "CUSTOM_7")
    picture(s, os.path.join(FIG, "fig_diagram_neurstore.png"), L, T, w=5.95, alt="How NeurStore saves one tensor")
    text(s, L, 4.2, 5.95, 0.6, "Defaults in the paper: tolerance 2^-24 (about 0.00000006), similarity threshold 0.16.", size=12)
    x, w = 7.05, R - 7.05
    panel(s, x, T, w, B - T, "what we ran")
    text(s, x + 0.2, T + 0.15, w - 0.4, 0.3, "What we ran", size=15, font=HEAD, color=NAVY)
    stat(s, x + 0.2, T + 0.4, w - 0.4, VALUES["e4_models"], "small models trained by us: unrelated ones and fine-tuned families", label_h=0.8)
    tag(s, "OURS", x + 0.2, T + 1.95)
    stat(s, x + 0.2, T + 2.08, w - 0.4, VALUES["e4_tensors"] + " / " + VALUES["e4_tensors"], "tensors where the authors' code and our Python version agree", color=TEAL_TEXT, label_h=0.8)


# Published vs reproduced compression ratios and the three related-model findings
def slide_neurstore_ratio(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_AND_BODY_1")
    chart_header(s, L, T, 5.2, "REPRODUCED", None, "Compression ratio by method (higher is better)")
    cats = ["ZSTD", "ELF", "NeurStore"]
    chart(s, "bar", L - 0.1, T + 0.62, 5.35, B - T - 0.62, cats,
          [("Published (800 models, 361 GB)", [1.10, 1.32, 1.38]),
           ("Reproduced by us (144 small models)", [KEY["exp4_ratio_zstd"], KEY["exp4_ratio_elf"], KEY["exp4_ratio_neurstore"]])],
          [LIGHT_SLATE, STEEL], 1.0, 1.8, 0.2, "compression ratio (1.0 = no saving)", number_format="0.0",
          labels={"format": "0.00"}, alt="Published and measured compression ratios")
    rows = [
        (VALUES["e4_share0"] + "x", "with no related models: about the same as ELF"),
        (VALUES["e4_share100"] + "x", "with only fine-tuned families"),
        ("15 bits", "per weight for an exact copy of a stored model"),
    ]
    x, w = 6.6, R - 6.6
    vline(s, x - 0.2, T + 0.05, B - 0.05)
    h = (B - T) / 3
    for i, (value, label) in enumerate(rows):
        y = T + i * h
        if i:
            hline(s, x, R, y)
        text(s, x, y + 0.12, 1.75, 0.5, value, size=24, font=HEAD, color=TEAL_TEXT, anchor="m")
        tag(s, "OURS", R - 0.82, y + 0.25, w=0.82)
        text(s, x, y + 0.68, w, h - 0.72, label, size=11)


# Accuracy, flexible loading and the printed-formula finding in three columns
def slide_neurstore_more(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "CUSTOM_6")
    cards = [
        ("REPRODUCED", "accuracy", "0 of " + VALUES["e4_models"], "models change a prediction at tolerances up to 0.00001. Clear accuracy loss starts near 0.005.", "Paper: no change below 0.00001", STEEL, STEEL_TEXT, SLATE_TEXT),
        ("REPRODUCED", "flexible_loading", VALUES["e4_flex_bits"] + " bits", "per weight are skipped when only the top 8 bits of each delta are loaded. All models stay within 1%.", "Paper: 8.4 bits; over 95% within 1%", STEEL, STEEL_TEXT, SLATE_TEXT),
        ("OURS", "formula", "2x", "the promised error with the formula as printed in the paper (it rounds down). The released code rounds to nearest and keeps the bound at the default setting.", "Printed formula differs from the code", TEAL, TEAL_TEXT, TEAL_TEXT),
    ]
    gap = 0.36
    w = (R - L - 2 * gap) / 3
    for i, (tg, ic, value, body, foot, rule_color, value_color, foot_color) in enumerate(cards):
        x = L + i * (w + gap)
        hline(s, x, x + w, T + 0.02, color=rule_color, width=2.25)
        icon(s, ic, x, T + 0.2, value + " " + body.split(".")[0], size=0.42)
        tag(s, tg, x + w - TAG_W, T + 0.3)
        text(s, x, T + 0.8, w, 0.6, value, size=28, font=HEAD, color=value_color, anchor="b")
        text(s, x, T + 1.5, w, 1.75, body, size=13, line=1.1)
        hline(s, x, x + w, B - 0.55)
        text(s, x, B - 0.47, w, 0.4, foot, size=10.5, italic=True, color=foot_color)


# Version-chain diagram of our extension with the idea and hypothesis
def slide_extension_idea(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_ONLY_1")
    tag(s, "OURS", L, T)
    picture(s, os.path.join(FIG, "fig_diagram_extension.png"), L, T + 0.4, w=5.95, alt="Versions of an embedding column stored as full copies and differences")
    text(s, L, 4.15, 5.95, 0.65, "Hypothesis: fewer bits than FP16, BF16 or FP8 at the same accuracy, when the model was only retrained.", size=12)
    x, w = 7.05, R - 7.05
    panel(s, x, T, w, B - T, "idea")
    text(s, x + 0.2, T + 0.15, w - 0.4, 0.3, "The idea", size=15, font=HEAD, color=NAVY)
    text(s, x + 0.2, T + 0.6, w - 0.4, 2.9, [
        {"runs": [("Bullion: fewer bits per value, each version stored separately", {})], "bullet": True, "after": 7},
        {"runs": [("NeurStore: error-bounded differences, but only for model weights", {})], "bullet": True, "after": 7},
        {"runs": [("Ours: error-bounded differences between versions of embeddings", {"bold": True, "color": TEAL_TEXT})], "bullet": True},
    ], size=11.5)


# Bits per value by retraining regime at FP16 accuracy, with the headline numbers
def slide_extension_result(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_ONLY_2")
    chart_header(s, L, T, 5.6, "OURS", None, "Bits per value at FP16 accuracy or better (lower is better)")
    regs = ["light", "medium", "heavy", "retrain"]
    cats = ["Light retraining", "Medium", "Heavy", "New model"]
    chart(s, "bar", L - 0.1, T + 0.62, 5.75, B - T - 0.62, cats, [
        ("FP16", [16, 16, 16, 16]),
        ("FP16 + ZSTD", [KEY["exp5_%s_FP16_fixed_zstd_bits" % r] for r in regs]),
        ("No difference (UQ) + ZSTD", [KEY["exp5_%s_FP16_uq_zstd_bits_rms" % r] for r in regs]),
        ("Difference (DQ, ours) + ZSTD", [KEY["exp5_%s_FP16_dq_zstd_bits_rms" % r] for r in regs]),
    ], [PALE_SLATE, SLATE, NAVY, TEAL], 0, 18, 4, "bits per stored value", labels={"format": "0.0", "size": 8},
        gap=50, alt="Bits per stored value for four storage methods")
    x, w = 6.75, R - 6.75
    panel(s, x, T, w, B - T, "takeaways")
    stat(s, x + 0.2, T + 0.1, w - 0.4, VALUES["e5_light"] + " bits", "instead of 16 after light retraining (%s%% less)" % VALUES["e5_saving"], color=TEAL_TEXT, label_h=0.5)
    stat(s, x + 0.2, T + 1.3, w - 0.4, js_str(KEY["exp5_light_FP16_dq_recall_rms_pct"]) + "%", "recall@10 (FP16: %s%%)" % js_str(KEY["exp5_light_FP16_fixed_recall_pct"]), label_h=0.3)
    hline(s, x + 0.2, x + w - 0.2, T + 2.35)
    text(s, x + 0.2, T + 2.5, w - 0.4, 1.35, "Same average error as FP16 and a smaller maximum error. No gain when the model is trained from scratch.", size=11.5, line=1.1)


# Bits against change between versions, and the read cost of a keyframe interval of 4
def slide_extension_cost(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "CUSTOM_6")
    chart_header(s, L, T, 5.6, "OURS", None, "Bits per value as two versions differ more (lower is better)")
    sweep = DATA["exp5_sweep"]
    cats = [js_str(c) + "%" for c in sweep["change_pct"]]
    chart(s, "line", L - 0.1, T + 0.62, 5.75, B - T - 0.62, cats, [
        ("Difference (DQ, ours) + ZSTD", sweep["dq_zstd"]),
        ("No difference (UQ) + ZSTD", sweep["uq_zstd"]),
        ("FP16", [16] * len(cats)),
    ], [TEAL, NAVY, SLATE], 0, 20, 4, "bits per stored value", category_title="change between two versions",
        alt="Bits per value as a function of the change between versions", dashed=(2,), squares=(1,))
    x, w = 6.75, R - 6.75
    panel(s, x, T, w, B - T, "reading cost")
    text(s, x + 0.2, T + 0.15, w - 0.4, 0.6, "A full copy every 4 versions", size=15, font=HEAD, color=NAVY)
    stat(s, x + 0.2, T + 0.72, w - 0.4, VALUES["e5_chain4_avg"] + " bits", "stored per value on average (FP16: 16)", color=TEAL_TEXT, label_h=0.45)
    stat(s, x + 0.2, T + 1.85, w - 0.4, VALUES["e5_chain4_read"] + " bits", "read per value for the worst-placed version", color=CORAL_TEXT, label_h=0.45)
    hline(s, x + 0.2, x + w - 0.2, T + 3.0)
    text(s, x + 0.2, T + 3.12, w - 0.4, 0.65, "Best for versions that are kept but rarely read.", size=12, bold=True)


# 2x2 grid of challenges and limits with the template icons
def slide_challenges(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "BLANK_1_1_1_1")
    items = [
        ("no_code", "No code or data for Bullion", "Our own implementation on generated data tests the mechanisms, not Bullion's production numbers."),
        ("database", "NeurStore not run as a database", "We compiled the authors' compression code and checked our Python version against it."),
        ("models", "No real models", "We trained 144 small models and varied how many are related."),
        ("comparison", "A fair comparison", "Matching only the maximum error favoured our method, so we used a stricter comparison."),
    ]
    gap = 0.4
    w = (R - L - gap) / 2
    h = 1.55
    vline(s, L + w + gap / 2, T + 0.05, T + 2 * h + 0.15)
    hline(s, L, R, T + h + 0.1)
    for i, (ic, head, body) in enumerate(items):
        x = L + (i % 2) * (w + gap)
        y = T + (i // 2) * (h + 0.2)
        icon(s, ic, x, y + 0.14, head, size=0.46)
        text(s, x + 0.66, y + 0.08, w - 0.66, 0.58, head, size=15, font=HEAD, color=NAVY, anchor="m")
        text(s, x + 0.66, y + 0.72, w - 0.66, 0.75, body, size=11.5, line=1.1)
    text(s, L, T + 2 * h + 0.42, R - L, 0.35, "No experiment was dropped; the results show trends at a small scale, not production values.", size=12, italic=True, color=CORAL_TEXT)


# Four takeaways on the dark layout
def slide_learned(deck, spec):
    s = deck.add(spec, "BLANK_1_1_1_1_1_1", keep=())
    text(s, 0.89, 0.85, 8.4, 0.75, spec["title"], size=36, font=HEAD, color=NAVY, anchor="b")
    text(s, 0.89, 1.7, 8.4, 0.45, "Both ideas hold up, each under a condition the papers do not state", size=15)
    items = [
        ("Deletion", "depends on where the deleted rows are"),
        ("List encoding", "depends on what you compare with"),
        ("NeurStore", "depends on how related the models are"),
        ("Our extension", "depends on small changes and rare reads: up to " + VALUES["e5_saving"] + "% fewer bits than FP16"),
    ]
    w, gap = 1.95, 0.2
    for i, (head, body) in enumerate(items):
        x = 0.89 + i * (w + gap)
        ours = i == 3
        text(s, x, 3.0, w, 0.4, head, size=17, font=HEAD, color=PALE_TEAL if ours else WHITE)
        hline(s, x, x + w - 0.2, 3.47, color=PALE_TEAL if ours else GOLD, width=1.0)
        text(s, x, 3.6, w, 0.9, body, size=12, color=PALE_TEXT, line=1.1)


REFERENCES = [
    ("G. Liao, Y. Liu, J. Chen, D. J. Abadi.", "Bullion: A Column Store for Machine Learning.", "CIDR 2025, Amsterdam. arXiv:2404.08901."),
    ("S. Xiang, S. Wang, X. Xiao, C. Yue, Z. Zhao, B. C. Ooi.", "NeurStore: Efficient In-database Deep Learning Model Management System.", "Proc. ACM Manag. Data 3(6), Article 344, 2025. doi:10.1145/3769809."),
    ("NeurDB project.", "NeurStore source code,", "commit 7f16d75. github.com/neurdb/neurstore."),
    ("European Parliament and Council.", "Regulation (EU) 2016/679 (General Data Protection Regulation).", "Official Journal of the EU, L 119, 2016."),
    ("Apache Software Foundation.", "Apache Parquet.", "parquet.apache.org."),
    ("Hyperparam.", "hyparquet and hyparquet-writer: Parquet reader and writer in JavaScript.", "github.com/hyparam/hyparquet."),
    ("Y. Collet, M. Kucherawy (Ed.).", "Zstandard Compression and the 'application/zstd' Media Type.", "RFC 8878, 2021. doi:10.17487/RFC8878."),
    ("Z. Su, A. Ahmed, Z. Wang, A. Anwar, Y. Cheng.", "Everything You Always Wanted to Know About Storage Compressibility of Pre-Trained ML Models but Were Afraid to Ask (ELF).", "PVLDB 17(8):2036-2049, 2024. doi:10.14778/3659437.3659456."),
    ("Y. A. Malkov, D. A. Yashunin.", "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.", "IEEE TPAMI 42(4):824-836, 2020. doi:10.1109/TPAMI.2018.2889473."),
    ("IEEE.", "IEEE Standard for Floating-Point Arithmetic (FP16).", "IEEE Std 754-2019. doi:10.1109/IEEESTD.2019.8766229."),
    ("D. Kalamkar et al.", "A Study of BFLOAT16 for Deep Learning Training.", "arXiv:1905.12322, 2019."),
    ("P. Micikevicius et al.", "FP8 Formats for Deep Learning.", "arXiv:2209.05433, 2022."),
    ("E. Alpaydin, C. Kaynak.", "Optical Recognition of Handwritten Digits.", "UCI Machine Learning Repository, 1998. doi:10.24432/C50P49."),
    ("F. Pedregosa et al.", "Scikit-learn: Machine Learning in Python.", "JMLR 12:2825-2830, 2011."),
]


# References in two columns, plus the template credit
def slide_references(deck, spec):
    s, (L, R, T, B) = deck.content(spec, "TITLE_ONLY")
    gap = 0.35
    w = (R - L - gap) / 2
    split = 7
    for col, chunk in enumerate((REFERENCES[:split], REFERENCES[split:])):
        paras = []
        for k, (authors, title, rest) in enumerate(chunk):
            n = col * split + k + 1
            paras.append({"runs": [("[%d]  " % n, {"bold": True, "color": NAVY}), (authors + " ", {}), (title + " ", {"italic": True}), (rest, {})], "after": 5})
        text(s, L + col * (w + gap), T - 0.05, w, B - T - 0.3, paras, size=9.5, line=1.05)
    text(s, L, B - 0.22, R - L, 0.22, "Slide design: Slidesgo template “Elegant and Clean Case Report”, with icons by Flaticon.", size=8.5, italic=True, color=MUTED)


# Closing slide
def slide_thanks(deck, spec):
    s = deck.add(spec, "BLANK_1_1_1_1_1_1_2", keep=(0, 1))
    fill_placeholder(s, 0, spec["title"])
    ph = fill_placeholder(s, 1, [[("Do you have any questions?", {"bold": True, "size": 14})]])
    text(s, 5.38, 2.55, 3.84, 0.9, ["Christian Rudziak  |  Connor Cassiotis", "Yonas Asmelash  |  Eyad Sharafeldin",
                                    {"runs": [("Group 33  |  COMPSCI 4411/9538", {"color": MUTED})], "align": "c"}],
         size=11, align="c", after=3)
    vline(s, 2.157, -0.04, 5.67, color=PAPER)
    rings(s, 2.23, 4.68)


DRAW = {
    "title": slide_title, "divider": slide_divider, "storage": slide_storage, "papers": slide_papers, "plan": slide_plan,
    "deletion_idea": slide_deletion_idea, "deletion_result": slide_deletion_result, "footer": slide_footer,
    "sliding_lists": slide_sliding_lists, "neurstore_idea": slide_neurstore_idea, "neurstore_ratio": slide_neurstore_ratio,
    "neurstore_more": slide_neurstore_more, "extension_idea": slide_extension_idea, "extension_result": slide_extension_result,
    "extension_cost": slide_extension_cost, "challenges": slide_challenges, "learned": slide_learned,
    "references": slide_references, "thanks": slide_thanks,
}


# Builds every slide in order, saves the deck and writes script_filled.json for build_script.py
def main():
    speakers, slides = load_content()
    deck = Deck(speakers)
    sections = [(s["number"], s["title"], speakers[s["speaker"]], s["description"]) for s in slides if s.get("kind") == "divider"]
    for spec in slides:
        if spec["id"] == "contents":
            slide_contents(deck, spec, sections)
        else:
            DRAW[spec["id"]](deck, spec)
    deck.prs.core_properties.title = "Database Storage for Machine Learning"
    deck.prs.core_properties.author = "Group 33"
    deck.save(OUT)

    # The script with the measured values filled in, for build_script.py
    filled = {
        "speakers": speakers,
        "slides": [{"number": i + 1, "speaker": speakers[x["speaker"]], "seconds": x["seconds"], "section": x["section"],
                    "title": x["title"], "script": fill(x["script"]), "cue": x["cue"]} for i, x in enumerate(slides)],
    }
    with open(os.path.join(HERE, "script_filled.json"), "w") as f:
        json.dump(filled, f, indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
