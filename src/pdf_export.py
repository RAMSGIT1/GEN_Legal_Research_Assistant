from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path


def export_chat(messages, title='Legal research chat'):
    buf = BytesIO()
    styles = getSampleStyleSheet()
    # Built-in Helvetica has limited Unicode coverage; use DejaVu when available.
    font = 'Helvetica'
    p = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if p.exists():
        if 'DejaVu' not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont('DejaVu', str(p)))
        font = 'DejaVu'
    for style in styles.byName.values():
        style.fontName = font
    story = [Paragraph(escape(title), styles['Title']), Spacer(1, 12)]
    def para(s, style='BodyText'):
        return Paragraph(escape(str(s)).replace('\n', '<br/>'), styles[style])
    for m in messages:
        content = m.get("content") or m.get("answer") or ""

        story.extend([
            para(m["role"].upper(), "Heading2"),
            para(content),
            Spacer(1, 8)
        ])
        for s in m.get('sources', []):
            story.append(para(f"[{s['label']}] {s['source']} | page {s.get('page') or 'N/A'} | chunk {s.get('chunk_id', 'N/A')}", 'Heading3'))
            story.append(para(s['text']))
        story.append(Spacer(1, 12))
    SimpleDocTemplate(buf, title=title).build(story)
    return buf.getvalue()
