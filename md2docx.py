"""md2docx.py — convert the manuscript markdown to a Word working draft.

Handles: #/##/### headings, **bold** / *italic* / ^{sup} / ~{sub} inline runs,
| pipe tables | (header bold), $$...$$ and $...$ math (kept as LaTeX text,
centered for display math), > blockquotes, - / 1. lists, --- rules.
Usage: python md2docx.py input.md output.docx
"""
import re
import sys

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

INLINE = re.compile(r'(\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|~\{.+?\}|`[^`]+`)')


def add_runs(par, text, base_bold=False):
    for tok in INLINE.split(text):
        if not tok:
            continue
        bold = italic = sup = sub = False
        if tok.startswith('**') and tok.endswith('**'):
            tok, bold = tok[2:-2], True
        elif tok.startswith('*') and tok.endswith('*') and len(tok) > 2:
            tok, italic = tok[1:-1], True
        elif tok.startswith('^{') and tok.endswith('}'):
            tok, sup = tok[2:-1], True
        elif tok.startswith('~{') and tok.endswith('}'):
            tok, sub = tok[2:-1], True
        elif tok.startswith('`') and tok.endswith('`'):
            tok = tok[1:-1]
        r = par.add_run(tok)
        r.bold = bold or base_bold
        r.italic = italic
        if sup:
            r.font.superscript = True
        if sub:
            r.font.subscript = True


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
    cells = [r for r in cells if not all(set(c) <= set('-: ') and c for c in r)]
    if not cells:
        return
    ncol = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = 'Table Grid'
    for i, row in enumerate(cells):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.paragraphs[0].text = ''
            add_runs(cell.paragraphs[0], row[j] if j < len(row) else '',
                     base_bold=(i == 0))
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)
    doc.add_paragraph()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1)

    lines = open(src, encoding='utf-8').read().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s.startswith('|'):
            block = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
            continue
        if s == '---':
            i += 1
            continue
        if s.startswith('$$'):
            block = [s]
            if not (s.endswith('$$') and len(s) > 3):
                i += 1
                while i < len(lines) and not lines[i].strip().endswith('$$'):
                    block.append(lines[i])
                    i += 1
                if i < len(lines):
                    block.append(lines[i])
            i += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, ' '.join(x.strip().strip('$') for x in block))
            continue
        if s.startswith('>'):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.4)
            add_runs(p, s.lstrip('> ').strip())
            i += 1
            continue
        m = re.match(r'^(#{1,4})\s+(.*)', s)
        if m:
            doc.add_heading(re.sub(r'\*\*|\*', '', m.group(2)),
                            level=len(m.group(1)))
            i += 1
            continue
        if re.match(r'^[-*]\s+', s):
            p = doc.add_paragraph(style='List Bullet')
            add_runs(p, re.sub(r'^[-*]\s+', '', s))
            i += 1
            continue
        if re.match(r'^\d+\.\s+', s):
            p = doc.add_paragraph(style='List Number')
            add_runs(p, re.sub(r'^\d+\.\s+', '', s))
            i += 1
            continue
        # plain paragraph (merge soft-wrapped continuation lines)
        block = [s]
        i += 1
        while i < len(lines):
            nx = lines[i].strip()
            if (not nx or nx.startswith(('#', '|', '>', '$$', '-', '*', '1.', '2.', '3.'))
                    or re.match(r'^\d+\.\s', nx)):
                break
            block.append(nx)
            i += 1
        p = doc.add_paragraph()
        add_runs(p, ' '.join(block))
    doc.save(dst)
    print(f'saved {dst} ({len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables)')


if __name__ == '__main__':
    main()
