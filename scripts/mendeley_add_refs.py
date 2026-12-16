"""Add 24 references to the Mendeley-cited manuscript (36 -> 60), renumber every citation by order
of first appearance, and write the Cell Press reference list.

The user's docx carries Mendeley Desktop citation fields (w:sdt with a MENDELEY_CITATION_v3_*
tag holding base64 JSON with the embedded CSL item data).  This script
  * keeps every existing field (they stay linked to the user's Mendeley library),
  * appends new items to existing fields where the new references belong to the same citation
    group, and inserts new Mendeley-format fields (with full CSL item data from Crossref, so the
    items can be imported into the library) elsewhere,
  * renumbers all fields by first appearance and updates both the visible superscript text and
    the field's citeprocText,
  * inserts the static reference list after the REFERENCES heading,
  * writes updatepaper1215/references/references_list.md (number, entry, DOI, PDF slot).
"""
import base64
import copy
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import uuid

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.text.run import Run

SRC = r'E:\cpsFormer\updatepaper1215\STAR-Methods-article-cpsformer-1215.docx'
OUT = r'E:\cpsFormer\updatepaper1215\STAR-Methods-article-cpsformer-1215-references.docx'
LIST_MD = r'E:\cpsFormer\updatepaper1215\references\references_list.md'
CSL_CACHE = r'E:\cpsFormer\code\refs60_csl_cache.json'
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
UA = {'User-Agent': 'refstyle/1.0 (mailto:kongyan@sjtu.edu.cn)'}

# ---------------------------------------------------------------------------------------------
# the 24 new references.  key -> dict(doi=...) fetches CSL-JSON from Crossref; dict(csl=...) is
# written by hand (conference / TMLR papers without a DOI).  `short` is the Cell Press journal
# abbreviation (or proceedings string) used in the reference list.
# ---------------------------------------------------------------------------------------------
NEW = {
    'vanderlaak2021': dict(doi='10.1038/s41591-021-01343-4', short='Nat. Med.'),
    'bera2019': dict(doi='10.1038/s41571-019-0252-y', short='Nat. Rev. Clin. Oncol.'),
    'echle2020bjc': dict(doi='10.1038/s41416-020-01122-x', short='Br. J. Cancer'),
    'dosovitskiy2021': dict(short='International Conference on Learning Representations (ICLR)', csl=dict(
        type='paper-conference',
        title='An image is worth 16x16 words: transformers for image recognition at scale',
        author=[dict(family='Dosovitskiy', given='Alexey'), dict(family='Beyer', given='Lucas'),
                dict(family='Kolesnikov', given='Alexander'), dict(family='Weissenborn', given='Dirk'),
                dict(family='Zhai', given='Xiaohua'), dict(family='Unterthiner', given='Thomas'),
                dict(family='Dehghani', given='Mostafa'), dict(family='Minderer', given='Matthias'),
                dict(family='Heigold', given='Georg'), dict(family='Gelly', given='Sylvain'),
                dict(family='Uszkoreit', given='Jakob'), dict(family='Houlsby', given='Neil')],
        **{'container-title': 'International Conference on Learning Representations (ICLR)',
           'container-title-short': 'International Conference on Learning Representations (ICLR)',
           'issued': {'date-parts': [[2021]]}, 'publisher': 'ICLR'})),
    'caron2021': dict(doi='10.1109/iccv48922.2021.00951',
                      short='In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)'),
    'oquab2024': dict(short='Transactions on Machine Learning Research', csl=dict(
        type='article-journal',
        title='DINOv2: learning robust visual features without supervision',
        author=[dict(family='Oquab', given='Maxime'), dict(family='Darcet', given='Timothée'),
                dict(family='Moutakanni', given='Théo'), dict(family='Vo', given='Huy V.'),
                dict(family='Szafraniec', given='Marc'), dict(family='Khalidov', given='Vasil'),
                dict(family='Fernandez', given='Patrick'), dict(family='Haziza', given='Daniel'),
                dict(family='Massa', given='Francisco'), dict(family='El-Nouby', given='Alaaeldin'),
                dict(family='Assran', given='Mahmoud'), dict(family='Ballas', given='Nicolas')],
        **{'container-title': 'Transactions on Machine Learning Research',
           'container-title-short': 'Transactions on Machine Learning Research',
           'issued': {'date-parts': [[2024]]}, 'publisher': 'TMLR'})),
    'huang2023plip': dict(doi='10.1038/s41591-023-02504-3', short='Nat. Med.'),
    'neidlinger2025': dict(doi='10.1038/s41551-025-01516-3', short='Nat. Biomed. Eng.'),
    'cabrita2020': dict(doi='10.1038/s41586-019-1914-8', short='Nature'),
    'meylan2022': dict(doi='10.1016/j.immuni.2022.02.001', short='Immunity'),
    'schumacher2022': dict(doi='10.1126/science.abf9419', short='Science'),
    'li2025tftyper': dict(doi='10.1093/bib/bbaf284', short='Brief. Bioinform.'),
    'he2022mae': dict(doi='10.1109/cvpr52688.2022.01553',
                      short='In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)'),
    'chen2018deeplab': dict(doi='10.1007/978-3-030-01234-2_49',
                            short='In Computer Vision – ECCV 2018, Lecture Notes in Computer Science'),
    'echle2020msi': dict(doi='10.1053/j.gastro.2020.06.021', short='Gastroenterology'),
    'dawood2026': dict(doi='10.1038/s41551-026-01616-8', short='Nat. Biomed. Eng.'),
    'shamai2022': dict(doi='10.1038/s41467-022-34275-9', short='Nat. Commun.'),
    'collins2024': dict(doi='10.1136/bmj-2023-078378', short='BMJ'),
    'bussola2021': dict(doi='10.1007/978-3-030-68763-2_13',
                        short='In Pattern Recognition. ICPR International Workshops and Challenges, Lecture Notes in Computer Science'),
    'chen2022porpoise': dict(doi='10.1016/j.ccell.2022.07.004', short='Cancer Cell'),
    'skrede2020': dict(doi='10.1016/s0140-6736(19)32998-8', short='Lancet'),
    'hickey2022': dict(doi='10.1038/s41592-021-01316-y', short='Nat. Methods'),
    'horst2024': dict(doi='10.1016/j.media.2024.103143', short='Med. Image Anal.'),
    'wang2022ctranspath': dict(doi='10.1016/j.media.2022.102559', short='Med. Image Anal.'),
}

# existing library items referenced by new citation groups (matched on DOI or title fragment)
EXISTING = {
    'ahmedt2022': dict(DOI='10.1016/j.compmedimag.2021.102027'),
    'brussee2025': dict(DOI='10.1016/j.media.2024.103444'),
    'wang2024chief': dict(DOI='10.1038/s41586-024-07894-z'),
    'ding2025titan': dict(DOI='10.1038/s41591-025-03982-3'),
    'bardes2022': dict(title='Vicreg'),
    'schurch2020': dict(DOI='10.1016/j.cell.2020.07.005'),
    'kather2019': dict(DOI='10.1038/s41591-019-0462-y'),
    'coudray2018': dict(DOI='10.1038/s41591-018-0177-5'),
    'kong2020seg': dict(DOI='10.3389/fbioe.2020.573866'),
}

# operations in document order:  ('insert', paragraph, anchor text, [keys]) inserts a new field
# after the anchor;  ('merge', paragraph, displayed label of the existing field, [keys]) appends items.
OPS = [
    ('insert', 25, 'close to ideal feature extractors.', ['vanderlaak2021', 'bera2019', 'echle2020bjc']),
    ('insert', 25, 'with DINOv2-style objectives', ['dosovitskiy2021', 'caron2021', 'oquab2024']),
    ('insert', 25, 'which trains vision-language alignment', ['huang2023plip']),
    ('insert', 25, 'mutation inference, and prognosis prediction', ['neidlinger2025']),
    ('merge', 25, '7–10', ['cabrita2020', 'meylan2022', 'schumacher2022']),
    ('merge', 26, '15,16', ['li2025tftyper']),
    ('insert', 26, 'rather than task labels', ['he2022mae']),
    ('merge', 27, '26', ['chen2018deeplab']),
    ('merge', 54, '30', ['echle2020msi', 'dawood2026']),
    ('merge', 56, '31', ['shamai2022']),
    ('insert', 62, 'routinely presented as the topological missing link', ['ahmedt2022', 'brussee2025']),
    ('insert', 64, 'with an auxiliary tumor-type classifier', ['wang2024chief', 'ding2025titan']),
    ('insert', 66, 'into an isotropic, scale-invariant region encoder', ['bardes2022', 'caron2021']),
    ('insert', 66, 'benchmarked on functionally phenotyped cell graphs', ['hickey2022', 'schurch2020']),
    ('insert', 68, 'sets performance at the tile level,', ['neidlinger2025']),
    ('insert', 68, 'drug-response, and MSI-H prediction',
     ['skrede2020', 'shamai2022', 'echle2020msi', 'kather2019', 'coudray2018']),
    ('insert', 68, 'over clinical covariates under standard fusion', ['chen2022porpoise']),
    ('insert', 68, 'degrades mutation AUROC on both hosts', ['dawood2026']),
    ('merge', 68, '32', ['collins2024', 'bussola2021']),
    ('insert', 71, 'which is domain-sensitive', ['chen2018deeplab', 'kong2020seg', 'horst2024']),
    ('insert', 109, 'a DeepLabv3 semantic model', ['chen2018deeplab', 'horst2024']),
    ('insert', 150, 'from pre-extracted features', ['wang2024chief', 'wang2022ctranspath']),
]


# --------------------------------------------------------------------------------------------- helpers
def decode_tag(val):
    pl = val[len('MENDELEY_CITATION_v3_'):]
    pl += '=' * (-len(pl) % 4)
    return json.loads(base64.urlsafe_b64decode(pl).decode('utf-8'))


def encode_tag(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return 'MENDELEY_CITATION_v3_' + base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')


def fields_of(par):
    return [c for c in par._p if c.tag == W + 'sdt' and (c.find(qn('w:sdtPr')) is not None)
            and (c.find(qn('w:sdtPr')).find(qn('w:tag')) is not None)
            and c.find(qn('w:sdtPr')).find(qn('w:tag')).get(qn('w:val')).startswith('MENDELEY_CITATION_v3_')]


def field_json(sdt):
    return decode_tag(sdt.find(qn('w:sdtPr')).find(qn('w:tag')).get(qn('w:val')))


def set_field_json(sdt, obj):
    sdt.find(qn('w:sdtPr')).find(qn('w:tag')).set(qn('w:val'), encode_tag(obj))
    sdt.find(qn('w:sdtPr')).find(qn('w:id')).set(qn('w:val'), str(random.randint(-2_000_000_000, 2_000_000_000)))


def set_field_text(sdt, text):
    content = sdt.find(qn('w:sdtContent'))
    runs = [r for r in content if r.tag == W + 'r']
    for r in runs[1:]:
        content.remove(r)
    ts = runs[0].findall(qn('w:t'))
    for t in ts[1:]:
        runs[0].remove(t)
    ts[0].text = text
    ts[0].set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')


def field_text(sdt):
    return ''.join(t.text or '' for t in sdt.iter(qn('w:t')))


def fetch_csl(doi):
    cache = json.load(open(CSL_CACHE, encoding='utf-8')) if os.path.exists(CSL_CACHE) else {}
    if doi not in cache:
        url = f'https://api.crossref.org/works/{urllib.parse.quote(doi)}/transform/application/vnd.citationstyles.csl+json'
        req = urllib.request.Request(url, headers={**UA, 'Accept': 'application/vnd.citationstyles.csl+json'})
        with urllib.request.urlopen(req, timeout=40) as r:
            cache[doi] = json.load(r)
        json.dump(cache, open(CSL_CACHE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        time.sleep(0.3)
    return cache[doi]


def normalise_csl(raw, short):
    """Keep the keys Mendeley embeds; convert Crossref types to CSL types."""
    typ = raw.get('type', 'article-journal')
    typ = {'journal-article': 'article-journal', 'proceedings-article': 'paper-conference',
           'book-chapter': 'chapter'}.get(typ, typ)
    uid = str(uuid.uuid4())
    out = dict(type=typ, id=uid, title=raw['title'])
    au = []
    for a in raw.get('author', []):
        if a.get('family'):
            au.append(dict(family=a['family'], given=a.get('given', '')))
    out['author'] = au
    if raw.get('container-title'):
        out['container-title'] = raw['container-title']
    out['container-title-short'] = short
    if raw.get('DOI'):
        out['DOI'] = raw['DOI']
    if raw.get('volume'):
        out['volume'] = raw['volume']
    if raw.get('page'):
        out['page'] = raw['page']
    elif raw.get('article-number'):
        out['page'] = raw['article-number']
    if raw.get('publisher'):
        out['publisher'] = raw['publisher']
    if raw.get('issued'):
        out['issued'] = {'date-parts': [[raw['issued']['date-parts'][0][0]]]}
    return out


def plain_run(r_el):
    return all(c.tag in (W + 't', W + 'rPr') for c in r_el)


def insert_element_after(par, offset, el):
    pos = 0
    for run in par.runs:
        n = len(run.text)
        if pos < offset < pos + n:
            if not plain_run(run._r):
                raise RuntimeError(f'cannot split non-text run at {offset}')
            rel = offset - pos
            tail_el = copy.deepcopy(run._r)
            run._r.addnext(tail_el)
            full = run.text
            run.text = full[:rel]
            Run(tail_el, par).text = full[rel:]
            run._r.addnext(el)
            tidy_after(el, par)
            return
        if offset == pos + n:
            run._r.addnext(el)
            tidy_after(el, par)
            return
        pos += n
    raise RuntimeError(f'offset {offset} beyond paragraph (len {pos})')


def tidy_after(el, par):
    """Collapse the doubled space that removed citations left behind after a citation."""
    sib = el.getnext()
    first = None
    while sib is not None and sib.tag != W + 'r':
        sib = sib.getnext()
    if sib is None:
        return
    first = Run(sib, par)
    nxt = sib.getnext()
    while nxt is not None and nxt.tag != W + 'r':
        nxt = nxt.getnext()
    second = Run(nxt, par) if nxt is not None else None
    if first.text.startswith('  '):
        first.text = first.text[1:]
    elif first.text == ' ' and second is not None and second.text.startswith(' '):
        second.text = second.text[1:]
    if first.text == '':
        sib.getparent().remove(sib)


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


def initials(given):
    out = []
    for part in given.replace('.', ' ').split():
        out.append('-'.join(q[0].upper() + '.' for q in part.split('-') if q) if '-' in part else part[0].upper() + '.')
    return ''.join(out)


def year_of(csl):
    return csl.get('issued', {}).get('date-parts', [[None]])[0][0]


FORMAT_FIX = {   # keyed by lower-case DOI or by a title fragment: tidy Cell Press strings for library items
    '10.1109/iccvw.2019.00050': dict(title='CGC-Net: cell graph convolutional network for grading of colorectal cancer histology images',
                                     where='In Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW), pp. 388–398.'),
    'deep sets': dict(title='Deep sets', where='In Advances in Neural Information Processing Systems 30 (NeurIPS).'),
    'inductive representation learning on large graphs': dict(where='In Advances in Neural Information Processing Systems 30 (NeurIPS), pp. 1025–1036.'),
    'set transformer': dict(title='Set Transformer: a framework for attention-based permutation-invariant neural networks',
                            where='In Proceedings of the 36th International Conference on Machine Learning, PMLR 97, pp. 3744–3754.'),
    'attention-based deep multiple instance learning': dict(where='In Proceedings of the 35th International Conference on Machine Learning, PMLR 80, pp. 2127–2136.'),
    'a simple framework for contrastive': dict(title='A simple framework for contrastive learning of visual representations',
                                               where='In Proceedings of the 37th International Conference on Machine Learning, PMLR 119, pp. 1597–1607.'),
    'momentum contrast': dict(title='Momentum contrast for unsupervised visual representation learning',
                              where='In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 9726–9735.'),
    'vicreg': dict(title='VICReg: variance-invariance-covariance regularization for self-supervised learning',
                   where='In International Conference on Learning Representations (ICLR).'),
    'graph attention networks': dict(where='In International Conference on Learning Representations (ICLR).'),
    'semi-supervised classification with graph convolutional': dict(where='In International Conference on Learning Representations (ICLR).'),
    'sparse multi-modal graph transformer': dict(where='In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 11547–11557.'),
    'distilling the knowledge': dict(title='Distilling the knowledge in a neural network', where='arXiv preprint arXiv:1503.02531.'),
    'cptac data portal': dict(title='The CPTAC Data Portal: a resource for cancer proteomics research',
                              where='J. Proteome Res. 14, 2707–2713.'),
    'cancer genome atlas (tcga)': dict(title='The Cancer Genome Atlas (TCGA): an immeasurable source of knowledge',
                                       where='Contemp. Oncol. (Pozn.) 19, A68–A77.'),
    'random survival forests': dict(where='Ann. Appl. Stat. 2, 841–860.'),
    'biomechanics-driven 3d': dict(title='Biomechanics-driven 3D architecture inference from histology using CellSqueeze3D',
                                   where='Adv. Sci. 13, e18706.'),
    'transformer with convolution and graph-node': dict(title='Transformer with convolution and graph-node co-embedding: an accurate and interpretable vision backbone for computational pathology',
                                                        where='Med. Image Anal. 91, 103040.', family_fix={'Xiao Xiao': 'Xiao'}),
    'nuclear segmentation in histopathological': dict(title='Nuclear segmentation in histopathological images using two-stage stacked U-Nets trained with a small dataset',
                                                      where='Front. Bioeng. Biotechnol. 8, 573866.'),
    'spatial heterogeneity of infiltrating': dict(where='Transl. Oncol. 50, 102143.'),
    'hierarchical graph representations': dict(where='Med. Image Anal. 75, 102264.'),
    'tertiary lymphoid structures in cancer': dict(where='Science 375, eabf9419.'),
    'graph neural networks in histopathology': dict(title='Graph neural networks in histopathology: emerging trends and future directions'),
    'masked autoencoders': dict(title='Masked autoencoders are scalable vision learners', family_fix={'Dollar': 'Dollár'}),
    'emerging properties in self-supervised': dict(title='Emerging properties in self-supervised vision transformers'),
    'encoder-decoder with atrous': dict(title='Encoder-decoder with atrous separable convolution for semantic image segmentation'),
    'clinical-grade detection of microsatellite': dict(title='Clinical-grade detection of microsatellite instability in colorectal tumors by deep learning'),
    'ai slipping on tiles': dict(title='AI slipping on tiles: data leakage in digital pathology'),
    'cellvit': dict(title='CellViT: vision transformers for precise cell segmentation and classification'),
    'transformer-based unsupervised contrastive': dict(title='Transformer-based unsupervised contrastive learning for histopathological image classification'),
}


def fix_for(csl):
    key = (csl.get('DOI') or '').lower()
    if key in FORMAT_FIX:
        return FORMAT_FIX[key]
    t = csl.get('title', '').lower()
    for frag, fx in FORMAT_FIX.items():
        if not frag.startswith('10.') and frag in t:
            return fx
    return {}


def fix_page(page):
    return re.sub(r'^(\d+)-(\d+)', lambda m: f'{m.group(1)}–{m.group(2)}', page)


def format_ref(csl):
    fx = fix_for(csl)
    au = csl.get('author', [])
    ff = fx.get('family_fix', {})
    names = []
    for a in au:
        if not a.get('family'):
            continue
        fam = ff.get(a['family'], a['family'])
        ini = initials(a.get('given', ''))
        names.append(f'{fam}, {ini}' if ini else fam)
    if len(names) > 10:
        authors = ', '.join(names[:10]) + ', et al.'
    elif len(names) == 1:
        authors = names[0]
    else:
        authors = ', '.join(names[:-1]) + ', and ' + names[-1]
    title = fx.get('title', csl.get('title', '').strip())
    title = title if title.endswith(('?', '.', '!')) else title + '.'
    if 'where' in fx:
        where = fx['where']
    else:
        short = csl.get('container-title-short') or csl.get('container-title', '')
        vol, page = csl.get('volume', ''), fix_page(csl.get('page', ''))
        if csl.get('type') == 'article-journal':
            where = (f"{short} {vol}, {page}." if (vol and page) else
                     (f"{short} {vol}." if vol else (f"{short} {page}." if page else f"{short}.")))
        else:
            where = f"{short}, pp. {page}." if page else f"{short}."
    return f"{authors} ({year_of(csl)}). {title} {where}"


# --------------------------------------------------------------------------------------------- main
def main():
    doc = Document(SRC)
    P = doc.paragraphs

    # registry of items: id -> csl ; new items get fresh ids
    items = {}
    for par in P:
        for sdt in fields_of(par):
            for it in field_json(sdt).get('citationItems', []):
                items[it['id']] = it['itemData']
    by_doi = {v.get('DOI', '').lower(): k for k, v in items.items() if v.get('DOI')}
    by_title = [(k, v.get('title', '').lower()) for k, v in items.items()]

    def existing_id(spec):
        if 'DOI' in spec or 'Doi' in spec:
            d = (spec.get('DOI') or spec.get('Doi')).lower()
            for k, v in items.items():
                if v.get('DOI', '').lower() == d:
                    return k
            raise KeyError(f'existing item with DOI {d} not found')
        for k, t in by_title:
            if spec['title'].lower() in t:
                return k
        raise KeyError(f'existing item with title ~{spec["title"]} not found')

    new_ids = {}
    for key, spec in NEW.items():
        csl = normalise_csl(fetch_csl(spec['doi']), spec['short']) if 'doi' in spec else spec['csl']
        if 'csl' in spec:
            csl = dict(spec['csl'], id=str(uuid.uuid4()))
        new_ids[key] = csl['id']
        items[csl['id']] = csl

    def item_id(key):
        return new_ids[key] if key in NEW else existing_id(EXISTING[key])

    # apply operations
    template = fields_of(P[25])[0]
    for op in OPS:
        kind, pidx = op[0], op[1]
        par = P[pidx]
        ids = [item_id(k) for k in op[3]]
        if kind == 'merge':
            cands = [x for x in fields_of(par) if field_text(x) == op[2]]
            if len(cands) != 1:
                raise SystemExit(f'field {op[2]!r} not unique in paragraph {pidx}: {len(cands)}')
            sdt = cands[0]
            obj = field_json(sdt)
            have = {it['id'] for it in obj['citationItems']}
            for i in ids:
                if i not in have:
                    obj['citationItems'].append(dict(id=i, itemData=items[i], isTemporary=False))
            set_field_json(sdt, obj)
            print(f'[{pidx:3d}] merge  +{",".join(op[3])} into "{field_text(sdt)}"')
        else:
            text = par.text
            hits = [m.start() for m in re.finditer(re.escape(op[2]), text)]
            if not hits:
                raise SystemExit(f'anchor not found in paragraph {pidx}: {op[2]!r}')
            el = copy.deepcopy(template)
            obj = dict(citationID=f'MENDELEY_CITATION_{uuid.uuid4()}', properties={'noteIndex': 0}, isEdited=False,
                       manualOverride={'isManuallyOverridden': False, 'citeprocText': '<sup></sup>',
                                       'manualOverrideText': ''},
                       citationItems=[dict(id=i, itemData=items[i], isTemporary=False) for i in ids])
            set_field_json(el, obj)
            set_field_text(el, '?')
            insert_element_after(par, hits[0] + len(op[2]), el)
            print(f'[{pidx:3d}] insert +{",".join(op[3])} after {op[2][:50]!r}')

    # renumber every field by first appearance
    order = []
    for par in P:
        for sdt in fields_of(par):
            obj = field_json(sdt)
            for it in obj['citationItems']:
                if it['id'] not in order:
                    order.append(it['id'])
    num = {i: n + 1 for n, i in enumerate(order)}
    changed = 0
    for par in P:
        for sdt in fields_of(par):
            obj = field_json(sdt)
            label = compress([num[it['id']] for it in obj['citationItems']])
            if field_text(sdt) != label:
                changed += 1
            set_field_text(sdt, label)
            obj['manualOverride']['citeprocText'] = f'<sup>{label}</sup>'
            set_field_json(sdt, obj)
    print(f'\n{len(order)} unique references; renumbered fields changed: {changed}')

    # static reference list
    head = next(p for p in P if p.text.strip().upper() == 'REFERENCES' and p.style.name.startswith('Heading'))
    cur = head
    lines = ['# References (Cell Press numbered style, order of first citation)', '',
             '| # | Reference | DOI | PDF |', '|---|---|---|---|']
    for i, iid in enumerate(order, 1):
        csl = items[iid]
        entry = f'{i}. {format_ref(csl)}'
        new_p = OxmlElement('w:p')
        cur._p.addnext(new_p)
        para = Paragraph(new_p, cur._parent)
        para.style = doc.styles['Normal']
        para.add_run(entry)
        cur = para
        doi = csl.get('DOI', '')
        lines.append(f"| {i} | {entry} | {('https://doi.org/' + doi) if doi else ''} | |")
    doc.save(OUT)
    os.makedirs(os.path.dirname(LIST_MD), exist_ok=True)
    with open(LIST_MD, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved', OUT)
    for i, iid in enumerate(order, 1):
        print(f'{i:2d}. {format_ref(items[iid])[:150]}')


if __name__ == '__main__':
    main()
