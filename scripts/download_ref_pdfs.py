"""Download open-access PDFs for the 60 references of the referenced manuscript.

Order of attempts per item: Semantic Scholar open PDF -> Unpaywall -> Europe PMC (PMC PDF render)
-> known arXiv / CVF / PMLR links for conference papers.  Every download is validated by the
%PDF magic bytes and a minimum size.  Results go to updatepaper1215/references/pdfs/ and the
PDF column of references_list.md is updated.
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request

from docx import Document
from docx.oxml.ns import qn

DOCX = r'E:\cpsFormer\updatepaper1215\STAR-Methods-article-cpsformer-1215-references.docx'
OUT_DIR = r'E:\cpsFormer\updatepaper1215\references\pdfs'
LIST_MD = r'E:\cpsFormer\updatepaper1215\references\references_list.md'
LOG = r'E:\cpsFormer\updatepaper1215\references\download_log.md'
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36'}

ARXIV = {  # title fragment -> arXiv id (conference / preprint papers without DOI or with blocked publishers)
    'semi-supervised classification with graph convolutional': '1609.02907',
    'inductive representation learning on large graphs': '1706.02216',
    'deep sets': '1703.06114',
    'set transformer': '1810.00825',
    'graph attention networks': '1710.10903',
    'a simple framework for contrastive': '2002.05709',
    'vicreg': '2105.04906',
    'an image is worth 16x16 words': '2010.11929',
    'dinov2': '2304.07193',
    'distilling the knowledge': '1503.02531',
    'attention-based deep multiple instance learning': '1802.04712',
    'emerging properties in self-supervised': '2104.14294',
    'masked autoencoders are scalable': '2111.06377',
    'momentum contrast for unsupervised': '1911.05722',
    'hierarchical graph representations in digital pathology': '2107.08511',
}
DIRECT = {  # title fragment -> list of direct PDF links
    'attention-based deep multiple instance learning': ['https://proceedings.mlr.press/v80/ilse18a/ilse18a.pdf'],
    'set transformer': ['https://proceedings.mlr.press/v97/lee19d/lee19d.pdf'],
    'a simple framework for contrastive': ['https://proceedings.mlr.press/v119/chen20j/chen20j.pdf'],
    'emerging properties in self-supervised': ['https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf'],
    'masked autoencoders are scalable': ['https://openaccess.thecvf.com/content/CVPR2022/papers/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.pdf'],
    'momentum contrast for unsupervised': ['https://openaccess.thecvf.com/content_CVPR_2020/papers/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.pdf'],
}


def get_json(url, timeout=30):
    req = urllib.request.Request(url, headers={**UA, 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def try_pdf(url, timeout=40):
    """Return bytes if the URL yields a PDF, else None (with the reason)."""
    if not url:
        return None, 'no url'
    try:
        req = urllib.request.Request(url, headers={**UA, 'Accept': 'application/pdf,*/*'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        if data[:5] == b'%PDF-' and len(data) > 30_000:
            return data, 'ok'
        return None, f'not pdf ({len(data)} bytes, {data[:15]!r})'
    except Exception as e:  # noqa: BLE001
        return None, f'{type(e).__name__}: {str(e)[:80]}'


def slug(s):
    return re.sub(r'[^A-Za-z0-9]+', '', s)[:24]


def main():
    d = Document(DOCX)
    items = []
    for par in d.paragraphs:
        for c in par._p:
            if c.tag != qn('w:sdt'):
                continue
            pr = c.find(qn('w:sdtPr'))
            tag = pr.find(qn('w:tag')) if pr is not None else None
            if tag is None or not tag.get(qn('w:val')).startswith('MENDELEY_CITATION_v3_'):
                continue
            pl = tag.get(qn('w:val'))[len('MENDELEY_CITATION_v3_'):]
            pl += '=' * (-len(pl) % 4)
            import base64
            obj = json.loads(base64.urlsafe_b64decode(pl).decode('utf-8'))
            for it in obj['citationItems']:
                if it['id'] not in [x['id'] for x in items]:
                    rec = dict(it['itemData'])
                    rec['id'] = it['id']
                    items.append(rec)
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for n, it in enumerate(items, 1):
        title = it.get('title', '')
        doi = (it.get('DOI') or '').replace('https://doi.org/', '')
        first = (it.get('author') or [{}])[0].get('family', 'Anon').replace(' ', '')
        year = it.get('issued', {}).get('date-parts', [[None]])[0][0]
        fname = f"{n:02d}_{slug(first)}_{year}.pdf"
        fpath = os.path.join(OUT_DIR, fname)
        if os.path.exists(fpath):
            rows.append((n, title, fname, 'cached'))
            continue
        tried, data = [], None
        # 1) Semantic Scholar
        s2_arxiv = None
        try:
            q = f'DOI:{doi}' if doi else f'search?query={urllib.parse.quote(title[:120])}&'
            url = f'https://api.semanticscholar.org/graph/v1/paper/{q}' if doi else f'https://api.semanticscholar.org/graph/v1/paper/search?query={urllib.parse.quote(title[:120])}&limit=1'
            m = get_json(url + ('?fields=openAccessPdf,externalIds,title' if doi else '&fields=openAccessPdf,externalIds,title'), timeout=30)
            if not doi and m.get('data'):
                m = m['data'][0]
            s2_arxiv = (m.get('externalIds') or {}).get('ArXiv')
            u = (m.get('openAccessPdf') or {}).get('url')
            if u:
                data, why = try_pdf(u)
                tried.append(f'S2 {u[:70]} -> {why}')
            else:
                tried.append('S2 -> no OA pdf')
        except Exception as e:  # noqa: BLE001
            tried.append(f'S2 error {str(e)[:60]}')
        time.sleep(1.2)
        # 2) Unpaywall
        if data is None and doi:
            try:
                m = get_json(f'https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email=kongyan@sjtu.edu.cn')
                locs = ([m.get('best_oa_location')] if m.get('best_oa_location') else []) + (m.get('oa_locations') or [])
                for loc in locs:
                    for u in (loc.get('url_for_pdf'), loc.get('url')):
                        if not u:
                            continue
                        data, why = try_pdf(u)
                        tried.append(f'UP {u[:70]} -> {why}')
                        if data:
                            break
                    if data:
                        break
                if not locs:
                    tried.append('UP -> not OA')
            except Exception as e:  # noqa: BLE001
                tried.append(f'UP error {str(e)[:60]}')
        # 3) Europe PMC
        if data is None and doi:
            try:
                m = get_json(f'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:{urllib.parse.quote(doi)}&format=json&resultType=lite')
                res = (m.get('resultList') or {}).get('result') or []
                if res and res[0].get('pmcid'):
                    u = f"https://europepmc.org/articles/{res[0]['pmcid']}?pdf=render"
                    data, why = try_pdf(u, timeout=60)
                    tried.append(f'EPMC {u} -> {why}')
                else:
                    tried.append('EPMC -> no pmcid')
            except Exception as e:  # noqa: BLE001
                tried.append(f'EPMC error {str(e)[:60]}')
        # 4) arXiv / CVF / PMLR
        if data is None:
            tl = title.lower()
            for frag, aid in ARXIV.items():
                if frag in tl:
                    u = f'https://arxiv.org/pdf/{aid}'
                    data, why = try_pdf(u)
                    tried.append(f'arXiv {u} -> {why}')
                    break
            if data is None and s2_arxiv:
                data, why = try_pdf(f'https://arxiv.org/pdf/{s2_arxiv}')
                tried.append(f'arXiv(S2) {s2_arxiv} -> {why}')
            if data is None:
                for frag, urls in DIRECT.items():
                    if frag in tl:
                        for u in urls:
                            data, why = try_pdf(u)
                            tried.append(f'direct {u[:70]} -> {why}')
                            if data:
                                break
                        if data:
                            break
        if data:
            open(fpath, 'wb').write(data)
            rows.append((n, title, fname, f'ok ({len(data) // 1024} KB) via ' + tried[-1].split(' -> ')[0][:40]))
        else:
            rows.append((n, title, None, 'NOT DOWNLOADED'))
        print(f'{n:2d} {"OK " if data else "-- "} {first} {year} {title[:60]}')
        for t in tried:
            print('      ', t[:150])
    # update the markdown list
    lines = open(LIST_MD, encoding='utf-8').read().split('\n')
    out = []
    for ln in lines:
        m = re.match(r'\| (\d+) \| (.*?) \| (.*?) \| (.*?)\s*\|$', ln)
        if m:
            n = int(m.group(1))
            f = next((r[2] for r in rows if r[0] == n), None)
            st = next((r[3] for r in rows if r[0] == n), '')
            ln = f'| {n} | {m.group(2)} | {m.group(3)} | {"pdfs/" + f if f else "— (no open-access PDF; " + st + ")"} |'
        out.append(ln)
    open(LIST_MD, 'w', encoding='utf-8', newline='\n').write('\n'.join(out))
    ok = sum(1 for r in rows if r[2])
    with open(LOG, 'w', encoding='utf-8', newline='\n') as f:
        f.write(f'# PDF download log — {ok}/{len(rows)} open-access PDFs saved\n\n')
    print(f'\nsaved {ok}/{len(rows)} PDFs')
    json.dump(rows, open(os.path.join(OUT_DIR, '_manifest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
