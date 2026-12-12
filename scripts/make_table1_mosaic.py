"""
make_table1_mosaic.py — Table 1 of the manuscript from the paired-mosaic statistics.

Reads the per-model statistics written by mosaic_stats400.py (one or more *_stats.csv
covering the same anchors) and prints the Markdown table for the models listed in ROWS
(display name, colour-free).  Gaps are SAME − MIXED; matched gaps are SAME − MIXED_MATCHED
(density-matched partners); brackets are bootstrap 95% CIs over the 370 anchors.

usage: python make_table1_mosaic.py <dir with *_stats.csv> [output .md]
"""
import os
import sys

import pandas as pd

# (name in the statistics, display name, bold)
ROWS = [
    ('enh_no_sac_final', 'UNI2-hosted, type-loss only (no SAC, w_con = 0)', False),
    ('CPSformer_enh', 'CPSformer-E (UNI2-hosted, full GAT–Transformer)', True),
    ('CPSformer_enh_typed', 'CPSformer-E-typed (16-cluster morphology embedding)', False),
    ('enh_no_gat_final', 'UNI2-hosted, Transformer only (no graph)', False),
    ('enh_app_only_final', 'UNI2-hosted, mean pool + MLP (3.4M, no coords/graph)', True),
    ('enh_app_only_no_cls_final', 'UNI2-hosted, mean pool + MLP, pure SAC (delta = 0, zero labels)', True),
    ('enh_no_cls_final', 'UNI2-hosted, full GAT–Transformer, pure SAC (delta = 0, zero labels)', False),
    ('bne_full_v2_final', 'CPSformer (distilled ResNet-18, full GAT–Transformer)', True),
    ('bne_app_only_final', 'Distilled, mean pool + MLP (no coords/graph)', False),
    ('bne_no_cls_final', 'Distilled, pure SAC (delta = 0, zero labels)', False),
    ('UNI2_mean', 'UNI2 (seam-free region mean)', False),
    ('UNI2', 'UNI2 (tiled 2000×2000)', False),
    ('GIGAPATH', 'GigaPATH (tiled 2000×2000)', False),
    ('CONCH', 'CONCH (tiled 2000×2000)', False),
    ('ResNet50', 'ResNet-50 (tiled 2000×2000)', False),
    ('cellmean_uni2', 'Cell-mean of UNI2 cell crops (untrained)', False),
    ('cellmean_distilled', 'Cell-mean of distilled cell crops (untrained)', False),
]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'results/mosaic_paired'
    st = pd.concat([pd.read_csv(os.path.join(src, f)) for f in os.listdir(src)
                    if f.endswith('_stats.csv')]).drop_duplicates('model', keep='last').set_index('model')
    out = ['| Model | SAME | MIXED | MIXED-MATCHED | Gap [95% CI] | p | Density-matched gap [95% CI] | p |',
           '|---|---|---|---|---|---|---|---|']
    for key, label, bold in ROWS:
        if key not in st.index:
            out.append(f'| {label} | pending | | | | | | |')
            continue
        r = st.loc[key]
        name = f'**{label}**' if bold else label

        def p(v):
            if v < 1e-300:
                return '<10⁻³⁰⁰'
            mant, exp = f'{v:.0e}'.split('e')
            sup = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')
            return f'{mant}×10{str(int(exp)).translate(sup).replace("-", "⁻")}'
        b = (lambda s: f'**{s}**') if bold else (lambda s: s)
        out.append(f'| {name} | {r.same:.3f} ± {r.same_sd:.3f} | {r.mixed:.3f} ± {r.mixed_sd:.3f} '
                   f'| {r.mixed_matched:.3f} | {b(f"{r.gap:+.3f} [{r.gap_lo:.3f}, {r.gap_hi:.3f}]")} '
                   f'| {p(r.wilcoxon_p)} | {b(f"{r.gap_matched:+.3f} [{r.gap_matched_lo:.3f}, {r.gap_matched_hi:.3f}]")} '
                   f'| {p(r.wilcoxon_p_matched)} |')
    text = '\n'.join(out)
    print(text)
    if len(sys.argv) > 2:
        with open(sys.argv[2], 'w', encoding='utf-8') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
