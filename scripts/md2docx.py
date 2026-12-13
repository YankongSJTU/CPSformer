"""md2docx.py — convert the manuscript markdown to a clean Word document.

Handles: #/##/###/#### headings, **bold** / *italic* / ^{sup} / ~{sub} inline runs,
| pipe tables | (header bold), $$...$$ and $...$ math (converted to clean Unicode
with Word superscript/subscript runs), > blockquotes, - / 1. lists, --- rules.
Usage: python md2docx.py input.md output.docx
"""
import re
import sys

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

INLINE = re.compile(
    r'(\$\$.+?\$\$|\$[^$\n]+?\$|\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|~\{.+?\}|`[^`]+`)'
)

LATEX_REPL = [
    (r'\\mathcal\s*\{L\}|\\mathcal\s+L(?![A-Za-z])', 'L'),
    (r'\\mathcal\s*\{N\}|\\mathcal\s+N(?![A-Za-z])', 'N'),
    (r'\\mathbb\s*\{R\}', 'ℝ'),
    (r'\\mathbb\s*\{1\}', '𝟙'),
    (r'\\mathrm\s*\{([^}]+)\}', r'\1'),
    (r'\\mathbf\s*\{([^}]+)\}', r'\1'),
    (r'\\mathbf\s+([A-Za-z])', r'\1'),
    (r'\\text\s*\{([^}]+)\}', r'\1'),
    (r'\\tilde\s+([A-Za-z])', lambda m: m.group(1) + '\u0303'),
    (r'\\tilde\s*\{([^}]+)\}', lambda m: m.group(1) + '\u0303'),
    (r'\\underbrace\s*\{((?:[^{}]|\{[^{}]*\})*)\}_\{([^}]+)\}', r'\1 [\2]'),
    (r'\\frac\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*\{((?:[^{}]|\{[^{}]*\})*)\}', r'(\1) / (\2)'),
    (r'\\tag\s*\{([^}]+)\}', r'   (\1)'),
    (r'\\alpha(?![A-Za-z])', 'α'),
    (r'\\beta(?![A-Za-z])', 'β'),
    (r'\\gamma(?![A-Za-z])', 'γ'),
    (r'\\delta(?![A-Za-z])', 'δ'),
    (r'\\theta(?![A-Za-z])', 'θ'),
    (r'\\phi(?![A-Za-z])', 'φ'),
    (r'\\mu(?![A-Za-z])', 'μ'),
    (r'\\sigma(?![A-Za-z])', 'σ'),
    (r'\\ell(?![A-Za-z])', 'ℓ'),
    (r'\\top(?![A-Za-z])', '⊤'),
    (r'\\times(?![A-Za-z])', '×'),
    (r'\\cdot(?![A-Za-z])', '·'),
    (r'\\in(?![A-Za-z])', '∈'),
    (r'\\le(?![A-Za-z])', '≤'),
    (r'\\ge(?![A-Za-z])', '≥'),
    (r'\\cup(?![A-Za-z])', '∪'),
    (r'\\sum(?![A-Za-z])', '∑'),
    (r'\\to(?![A-Za-z])', '→'),
    (r'\\dots(?![A-Za-z])|\\ldots(?![A-Za-z])', '…'),
    (r'\\lfloor(?![A-Za-z])', '⌊'),
    (r'\\rceil(?![A-Za-z])', '⌉'),
    (r'\\min(?![A-Za-z])', 'min'),
    (r'\\exp(?![A-Za-z])', 'exp'),
    (r'\\\|', '‖'),
    (r'\\\{', '{'),
    (r'\\\}', '}'),
    (r'\\[Bb]ig[lr]?(?![A-Za-z])|\\[Bb]igg[lr]?(?![A-Za-z])', ''),
    (r'\\qquad(?![A-Za-z])', '   '),
    (r'\\quad(?![A-Za-z])', '  '),
    (r'\\[,;! ]', ' '),
]


def clean_latex(expr):
    s = expr.strip()
    for pat, repl in LATEX_REPL:
        s = re.sub(pat, repl, s)
    s = re.sub(r' {2,}', ' ', s).strip()
    return s


def add_math_runs(par, expr, base_bold=False):
    """Emit a cleaned math string with Word superscript/subscript runs."""
    s = clean_latex(expr)
    i, n = 0, len(s)
    buf = []

    def flush():
        if buf:
            r = par.add_run(''.join(buf))
            r.bold = base_bold
            buf.clear()

    while i < n:
        ch = s[i]
        if ch in ('_', '^') and i + 1 < n:
            flush()
            is_sup = (ch == '^')
            i += 1
            if s[i] == '{':
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    if s[j] == '{':
                        depth += 1
                    elif s[j] == '}':
                        depth -= 1
                    j += 1
                content = s[i + 1:j - 1]
                i = j
            else:
                content = s[i]
                i += 1
            r = par.add_run(content)
            r.bold = base_bold
            if is_sup:
                r.font.superscript = True
            else:
                r.font.subscript = True
        else:
            buf.append(ch)
            i += 1
    flush()


def add_runs(par, text, base_bold=False):
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith('$$') and tok.endswith('$$') and len(tok) > 4:
            add_math_runs(par, tok[2:-2], base_bold=base_bold)
            continue
        if tok.startswith('$') and tok.endswith('$') and len(tok) > 2:
            add_math_runs(par, tok[1:-1], base_bold=base_bold)
            continue
        bold = italic = sup = sub = False
        if tok.startswith('**') and tok.endswith('**'):
            # Allow inline math/sup/sub inside bold runs
            inner = tok[2:-2]
            if any(x in inner for x in ('$', '^{', '~{', '`')):
                add_runs(par, inner, base_bold=True)
                continue
            tok, bold = inner, True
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
            expr = ' '.join(x.strip().strip('$') for x in block)
            add_math_runs(p, expr)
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
