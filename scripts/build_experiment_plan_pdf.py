#!/usr/bin/env python3
"""Render docs/experiment_supplement_plan.md as a landscape paper-style PDF.

Requires reportlab. Override PLAN_FONT_REGULAR / PLAN_FONT_BOLD on other platforms.
Markdown comments specify table layout and intentional page breaks.
"""
from __future__ import annotations
import html
import os
from pathlib import Path
import re
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, Image, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/experiment_supplement_plan.md'
OUTPUT = ROOT / 'docs/experiment_supplement_plan.pdf'
PAGE_W, PAGE_H = landscape(A4)
MARGIN = 34
WIDTH = PAGE_W - 2 * MARGIN
INK = colors.HexColor('#162129')
MUTED = colors.HexColor('#52616b')
ACCENT = colors.HexColor('#245b70')
RULE = colors.HexColor('#aeb8be')
TABLE_WIDTHS = {
    'main': [230] + [68] * 8,
    'sampling': [240, 72, 77, 77, 77, 77, 77, 77],
    'gpu': [260, 100, 100, 100, 110, 104],
}

def inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<link href="\2" color="#245b70">\1</link>', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'`([^`]+)`', r'<font color="#245b70">\1</font>', text)
    return text.replace('&lt;br&gt;', '<br/>')

def styles():
    common = dict(fontName='Plan', textColor=INK, wordWrap='CJK', splitLongWords=True)
    return {
        'title': ParagraphStyle('title', fontName='PlanBold', fontSize=20, leading=25, spaceAfter=6, textColor=INK),
        'h2': ParagraphStyle('h2', fontName='PlanBold', fontSize=14, leading=19, spaceBefore=9, spaceAfter=7, textColor=INK),
        'h3': ParagraphStyle('h3', fontName='PlanBold', fontSize=11.2, leading=16, spaceBefore=8, spaceAfter=5, textColor=ACCENT),
        'body': ParagraphStyle('body', fontSize=9.6, leading=13.5, spaceAfter=5, **common),
        'note': ParagraphStyle('note', fontSize=8.5, leading=11.8, spaceAfter=4, fontName='Plan', textColor=MUTED, wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontSize=9.2, leading=13, **common),
        'center': ParagraphStyle('center', fontSize=9.2, leading=13, alignment=TA_CENTER, **common),
        'header': ParagraphStyle('header', fontName='PlanBold', fontSize=9.1, leading=13, alignment=TA_CENTER, textColor=INK, wordWrap='CJK'),
    }

def make_table(rows, key, sty):
    raw_widths = TABLE_WIDTHS.get(key, [1] * len(rows[0]))
    widths = [x * WIDTH / sum(raw_widths) for x in raw_widths]
    data = [[Paragraph(inline(v), sty['header'] if r == 0 else sty['center'] if c > 0 else sty['cell']) for c, v in enumerate(row)] for r, row in enumerate(rows)]
    commands = [('LINEABOVE', (0, 0), (-1, 0), 1.1, INK), ('LINEBELOW', (0, 0), (-1, 0), .65, INK),
                ('LINEBELOW', (0, -1), (-1, -1), 1.1, INK), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]
    offset = 0
    if key == 'main':
        data.insert(0, [Paragraph('Method', sty['header']), Paragraph('Depth of Field · dof16', sty['header'])] + [''] * 3 + [Paragraph('Motion Blur · mbcam48', sty['header'])] + [''] * 3)
        data[1][0] = ''
        offset = 1
        commands += [('SPAN', (0, 0), (0, 1)), ('SPAN', (1, 0), (4, 0)), ('SPAN', (5, 0), (8, 0)),
                     ('LINEBELOW', (0, 0), (-1, 0), 0, colors.white),
                     ('LINEBELOW', (1, 0), (4, 0), .4, RULE), ('LINEBELOW', (5, 0), (8, 0), .4, RULE),
                     ('LINEBELOW', (0, 1), (-1, 1), .7, INK), ('LINEABOVE', (0, 4), (-1, 4), .4, RULE),
                     ('LINEABOVE', (0, len(data)-1), (-1, len(data)-1), .55, INK)]
    for r, row in enumerate(rows):
        if r and ('**' in row[0] or 'Ours' in row[0]):
            commands.append(('BACKGROUND', (0, r + offset), (-1, r + offset), colors.HexColor('#eef5f7')))
    if key == 'sampling':
        commands.append(('LINEABOVE', (0, -1), (-1, -1), .55, INK))
    table = Table(data, colWidths=widths, repeatRows=2 if key == 'main' else 1, hAlign='LEFT')
    table.setStyle(TableStyle(commands))
    return table

def decorate(canvas, doc):
    canvas.saveState()
    canvas.setFont('Plan', 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, PAGE_H - 23, 'Gaussian Point Splatting · 景深与运动模糊')
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 23, '实验方案 / 2026-12-04')
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(.4)
    canvas.line(MARGIN, 30, PAGE_W-MARGIN, 30)
    canvas.drawString(MARGIN, 17, '既有数据有出处；新增实验与核查项以“待测 / 待验”标记')
    canvas.drawRightString(PAGE_W-MARGIN, 17, str(doc.page))
    canvas.restoreState()

def build():
    regular_font = os.environ.get('PLAN_FONT_REGULAR', str(Path.home() / 'Library/Fonts/NotoSansSC.ttf'))
    bold_font = os.environ.get('PLAN_FONT_BOLD', '/System/Library/Fonts/STHeiti Medium.ttc')
    if not Path(regular_font).is_file() or not Path(bold_font).is_file():
        raise SystemExit('Set PLAN_FONT_REGULAR and PLAN_FONT_BOLD to available Chinese TrueType fonts.')
    pdfmetrics.registerFont(TTFont('Plan', regular_font))
    pdfmetrics.registerFont(TTFont('PlanBold', bold_font))
    pdfmetrics.registerFontFamily('Plan', normal='Plan', bold='PlanBold', italic='Plan', boldItalic='PlanBold')
    sty, story, table_key = styles(), [], None
    lines, i = SOURCE.read_text().splitlines(), 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line: continue
        if line == '<!-- pagebreak -->':
            story.append(PageBreak()); continue
        if line.startswith('<!-- table:'):
            table_key = line.split(':', 1)[1].split('-->')[0].strip(); continue
        if line.startswith('<!--'): continue
        if line.startswith('| '):
            rows = []
            while True:
                row = [v.strip() for v in line.strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+', v) for v in row): rows.append(row)
                if i >= len(lines) or not lines[i].startswith('|'): break
                line = lines[i].strip(); i += 1
            story += [make_table(rows, table_key, sty), Spacer(1, 7)]
            table_key = None; continue
        if line.startswith('!['):
            from reportlab.lib.utils import ImageReader
            match = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', line)
            path = (SOURCE.parent / match.group(2)).resolve()
            iw, ih = ImageReader(str(path)).getSize()
            image_width = WIDTH * .60
            story += [Image(str(path), width=image_width, height=image_width*ih/iw, hAlign='CENTER'), Spacer(1, 5)]; continue
        if line.startswith('# '): story.append(Paragraph(inline(line[2:]), sty['title']))
        elif line.startswith('## '): story.append(Paragraph(inline(line[3:]), sty['h2']))
        elif line.startswith('### '): story.append(Paragraph(inline(line[4:]), sty['h3']))
        elif line.startswith('> '): story.append(Paragraph(inline(line[2:]), sty['note']))
        else: story.append(Paragraph(inline(line), sty['body']))
    doc = BaseDocTemplate(str(OUTPUT), pagesize=(PAGE_W, PAGE_H), title='GPS 景深与运动模糊：论文式实验方案', author='项目实验组')
    doc.addPageTemplates(PageTemplate(id='main', frames=[Frame(MARGIN, 40, WIDTH, PAGE_H-82, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=decorate))
    doc.build(story)
    print(OUTPUT)

if __name__ == '__main__':
    build()
