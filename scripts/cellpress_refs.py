#!/usr/bin/env python3
"""
cellpress_refs.py — render the working manuscript in Cell Press numbered-reference style.

The working manuscript (CPSformer_full_manuscript.md) uses author-year citations and an
alphabetical reference list.  Cell Press journals number references in order of first
citation and print full author lists ("Surname, F.M., Surname, F.M., and Surname, F.M.
(Year). Title. Journal Volume, pages.").  This script produces that version as a
separate file, so the author-year master stays untouched:

  CPSformer_full_manuscript_cellpress.md   (+ .docx through md2docx.py)

Author lists come from Crossref (cached in cellpress_refs_cache.json); the six
NeurIPS / ICLR / ICML papers have no DOI and carry explicit author lists.  Volume,
pages and article numbers are the ones verified against Crossref on 2026-12-10.
Every substitution is printed for inspection.

Usage: python cellpress_refs.py [manuscript.md] [out.md]
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'revise', 'CPSformer_full_manuscript.md')
OUT = sys.argv[2] if len(sys.argv) > 2 else SRC.replace('.md', '_cellpress.md')
CACHE = os.path.join(HERE, 'cellpress_refs_cache.json')

# (first-author surname, year) -> record.  `doi` pulls the author list from Crossref;
# `authors` is an explicit Cell-style author string (proceedings without DOI).
REFS = {
    ('Ahmedt-Aristizabal', '2022'): dict(doi='10.1016/j.compmedimag.2021.102027',
        title='A survey on graph-based deep learning for computational histopathology',
        tail='Comput. Med. Imaging Graph. 95, 102027.'),
    ('Basavanhally', '2010'): dict(doi='10.1109/tbme.2009.2035305',
        title='Computerized image-based detection and grading of lymphocytic infiltration in HER2+ breast cancer histopathology',
        tail='IEEE Trans. Biomed. Eng. 57, 642–653.'),
    ('Bardes', '2022'): dict(authors='Bardes, A., Ponce, J., and LeCun, Y.',
        title='VICReg: variance-invariance-covariance regularization for self-supervised learning',
        tail='In International Conference on Learning Representations (ICLR).'),
    ('Brussee', '2025'): dict(doi='10.1016/j.media.2024.103444',
        title='Graph neural networks in histopathology: emerging trends and future directions',
        tail='Med. Image Anal. 101, 103444.'),
    ('Chen', '2024'): dict(doi='10.1038/s41591-024-02857-3',
        title='Towards a general-purpose foundation model for computational pathology',
        tail='Nat. Med. 30, 850–862.'),
    ('Chen', '2020'): dict(authors='Chen, T., Kornblith, S., Norouzi, M., and Hinton, G.',
        title='A simple framework for contrastive learning of visual representations',
        tail='In Proceedings of the 37th International Conference on Machine Learning, PMLR 119, pp. 1597–1607.'),
    ('Ding', '2025'): dict(doi='10.1038/s41591-025-03982-3',
        title='A multimodal whole-slide foundation model for pathology',
        tail='Nat. Med. 31, 3749–3761.'),
    ('Hamilton', '2017'): dict(authors='Hamilton, W.L., Ying, R., and Leskovec, J.',
        title='Inductive representation learning on large graphs',
        tail='In Advances in Neural Information Processing Systems 30 (NeurIPS).'),
    ('He', '2020'): dict(doi='10.1109/cvpr42600.2020.00975',
        title='Momentum contrast for unsupervised visual representation learning',
        tail='In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 9726–9735.'),
    ('Lee', '2019'): dict(authors='Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., and Teh, Y.W.',
        title='Set Transformer: a framework for attention-based permutation-invariant neural networks',
        tail='In Proceedings of the 36th International Conference on Machine Learning, PMLR 97, pp. 3744–3754.'),
    ('Lu', '2024'): dict(doi='10.1038/s41591-024-02856-4',
        title='A visual-language foundation model for computational pathology',
        tail='Nat. Med. 30, 863–874.'),
    ('Nakhli', '2023'): dict(doi='10.1109/cvpr52729.2023.01111',
        title='Sparse multi-modal graph transformer with shared-context processing for representation learning of giga-pixel images',
        tail='In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 11547–11557.'),
    ('Pati', '2020'): dict(doi='10.1007/978-3-030-60365-6_20',
        title='HACT-Net: a hierarchical cell-to-tissue graph neural network for histopathological image classification',
        tail='In Medical Image Computing and Computer Assisted Intervention – MICCAI 2020. Lecture Notes in Computer Science, pp. 208–219. Springer.'),
    ('Pocock', '2022'): dict(doi='10.1038/s43856-022-00186-5',
        title='TIAToolbox as an end-to-end library for advanced tissue image analytics',
        tail='Commun. Med. 2, 120.'),
    ('Saltz', '2018'): dict(doi='10.1016/j.celrep.2018.03.086',
        title='Spatial organization and molecular correlation of tumor-infiltrating lymphocytes using deep learning on pathology images',
        tail='Cell Rep. 23, 181–193.e7.'),
    ('Schürch', '2020'): dict(doi='10.1016/j.cell.2020.07.005',
        title='Coordinated cellular neighborhoods orchestrate antitumoral immunity at the colorectal cancer invasive front',
        tail='Cell 182, 1341–1359.e19.'),
    ('Veličković', '2018'): dict(authors='Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., and Bengio, Y.',
        title='Graph attention networks',
        tail='In International Conference on Learning Representations (ICLR).'),
    ('Vorontsov', '2024'): dict(doi='10.1038/s41591-024-03141-0',
        title='A foundation model for clinical-grade computational pathology and rare cancers detection',
        tail='Nat. Med. 30, 2924–2935.'),
    ('Wang', '2024'): dict(doi='10.1038/s41586-024-07894-z',
        title='A pathology foundation model for cancer diagnosis and prognosis prediction',
        tail='Nature 634, 970–978.'),
    ('Xu', '2024'): dict(doi='10.1038/s41586-024-07441-w',
        title='A whole-slide foundation model for digital pathology from real-world data',
        tail='Nature 630, 181–188.'),
    ('Zaheer', '2017'): dict(authors='Zaheer, M., Kottur, S., Ravanbakhsh, S., Poczos, B., Salakhutdinov, R.R., and Smola, A.J.',
        title='Deep sets',
        tail='In Advances in Neural Information Processing Systems 30 (NeurIPS).'),
    ('Zhou', '2019'): dict(doi='10.1109/iccvw.2019.00050',
        title='CGC-Net: cell graph convolutional network for grading of colorectal cancer histology images',
        tail='In Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW), pp. 388–398.'),
}

SURNAME = r"[A-Z][A-Za-z\-’'éèêëáíóúàèìòùäëïöüãõçščřžńćđ]+"
CITE = re.compile(rf"({SURNAME})(?: et al\.| and {SURNAME})?,? (\d{{4}})")
PAREN = re.compile(r"\(([^()]*)\)")


def crossref(doi):
    cache = json.load(open(CACHE, encoding='utf-8')) if os.path.exists(CACHE) else {}
    if doi not in cache:
        req = urllib.request.Request(f'https://api.crossref.org/works/{doi}',
                                     headers={'User-Agent': 'refstyle (mailto:huilu@sjtu.edu.cn)'})
        with urllib.request.urlopen(req, timeout=40) as r:
            m = json.load(r)['message']
        cache[doi] = dict(title=(m.get('title') or [''])[0], authors=m.get('author', []))
        json.dump(cache, open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        time.sleep(0.3)
    return cache[doi]


def initials(given):
    out = []
    for part in given.replace('.', ' ').split():
        if '-' in part:
            out.append('-'.join(q[0].upper() + '.' for q in part.split('-') if q))
        else:
            out.append(part[0].upper() + '.')
    return ''.join(out)


def author_string(rec):
    if 'authors' in rec:
        return rec['authors']
    au = crossref(rec['doi'])['authors']
    names = []
    for a in au:
        if 'family' in a:
            names.append(f"{a['family']}, {initials(a.get('given', ''))}")
        else:
            names.append(a.get('name', ''))
    if len(names) > 10:
        return ', '.join(names[:10]) + ', et al.'
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ', and ' + names[-1]


def compress(nums):
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if j - i < 1 else (f'{nums[i]}–{nums[j]}' if j - i >= 2 else f'{nums[i]},{nums[j]}'))
        i = j + 1
    return ','.join(out)


def main():
    text = open(SRC, encoding='utf-8').read()
    body, refs = text[:text.index('## References')], text[text.index('## References'):]

    # 1) collect citation keys in order of first appearance
    order = []

    def key(surname, year):
        k = (surname, year)
        if k not in REFS:
            raise SystemExit(f'unknown reference {k}')
        if k not in order:
            order.append(k)
        return order.index(k) + 1

    # parenthetical groups made only of citations
    def repl_paren(m):
        items = [x.strip() for x in m.group(1).split(';')]
        nums = []
        for it in items:
            c = CITE.fullmatch(it)
            if not c:
                return m.group(0)
            nums.append(key(c.group(1), c.group(2)))
        return '^{' + compress(nums) + '}'

    body = PAREN.sub(repl_paren, body)
    # narrative citations: "Surname et al. (2019)"
    def repl_narr(m):
        return f"{m.group(1)} et al. ^{{{key(m.group(1), m.group(2))}}}"
    body = re.sub(rf"({SURNAME}) et al\. \((\d{{4}})\)", repl_narr, body)
    # table cells / leftovers: "Surname et al., 2019"
    def repl_left(m):
        if (m.group(1), m.group(2)) not in REFS:          # not a citation (e.g. a year in prose)
            return m.group(0)
        return '^{' + str(key(m.group(1), m.group(2))) + '}'
    body = CITE.sub(repl_left, body)
    if re.search(rf"{SURNAME} et al\.,? \d{{4}}", body) or re.search(r"\(\d{4}\)", body.replace('^{', '')):
        print('WARNING: possible unconverted citation remains')

    # 2) reference list
    lines = ['## References', '']
    for k in order:
        rec = REFS[k]
        title, tail, au = rec['title'], rec['tail'], author_string(rec)
        if 'doi' in rec:
            cr_title = crossref(rec['doi'])['title'].lower().rstrip('.')
            if cr_title and cr_title[:40] != title.lower()[:40]:
                print(f'WARNING: title mismatch for {k}: crossref="{cr_title[:60]}" ours="{title[:60]}"')
        lines.append(f"{order.index(k) + 1}. {au} ({k[1]}). {title}. {tail}")
    unused = [k for k in REFS if k not in order]
    if unused:
        print('WARNING: references never cited:', unused)
    out = body.rstrip() + '\n\n' + '\n'.join(lines) + '\n'
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(out)
    print(f'{len(order)} references in citation order; superscript groups: '
          f'{len(re.findall(r"\^\{\d[^\}]*\}", body))}; written {OUT}')
    for k in order:
        print(f'  {order.index(k) + 1:2d}. {k[0]} {k[1]} -> {author_string(REFS[k])[:70]}')


if __name__ == '__main__':
    main()
