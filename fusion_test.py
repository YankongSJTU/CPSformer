#!/usr/bin/env python3
"""
fusion_test.py — the direct complementarity test.

Does concatenating CPSformer patient features with UNI2 patient features beat
UNI2 alone (and CPSformer alone) on driver-mutation prediction and survival?
Late fusion: z-score each block on the training fold, concatenate, same
classifier family as the canonical runs.

Usage (GPU6):  ../python_wrapper.sh fusion_test.py
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

PROJECT = '/export/home/kongyan/project/newcellformer'
MUT_DIR = '/export/home/kongyan/project/cellformer/data/HCmuta'

BLOCKS = {
    'UNI2':  f'{PROJECT}/features_UNI2',
    'CPS':   f'{PROJECT}/features_cpsformer_v2',
    'CPSv1': f'{PROJECT}/features_cpsformer',
}
COHORTS = ['BLCA','BRCA','CESC','COAD','DLBC','ESCA','GBM','HNSC','KIRC','KIRP',
           'LGG','LIHC','LUAD','LUSC','OV','PAAD','PRAD','READ','STAD','THCA','THYM','UCEC']
DRIVER = {'TP53','PTEN','RB1','APC','BRCA1','BRCA2','NF1','NF2','VHL','WT1','CDKN2A',
          'SMAD4','FBXW7','ARID1A','BAP1','SETD2','KDM6A','KMT2C','KMT2D','ATRX','IDH1',
          'IDH2','CDH1','RNF43','PBRM1','B2M','KRAS','NRAS','HRAS','BRAF','EGFR','ERBB2',
          'PIK3CA','FGFR3','MET','RET','ALK','ROS1','NTRK1','MAP2K1','CTNNB1','GNAS','JAK2',
          'MYD88','FGFR2','DDR2','AKT1','MTOR','SPOP','GTF2I','NOTCH1'}


def load_block(d, cohort):
    df = None
    for s in ['.cps_feature.csv', '1.cps_feature.csv', '.fm_feature.csv']:
        p = os.path.join(d, f'{cohort}{s}')
        if os.path.exists(p):
            x = pd.read_csv(p)
            df = x if df is None else pd.concat([df, x], ignore_index=True)
    if df is None:
        return None
    fcols = [c for c in df.columns if c not in ('samplename', 'imgname')]
    agg = df.groupby('samplename')[fcols].mean().reset_index()
    agg['samplename'] = agg['samplename'].str.replace('-', '.')
    return agg.set_index('samplename')


def load_mut(cohort):
    for s in ['.all', '1.all']:
        p = os.path.join(MUT_DIR, f'{cohort}{s}')
        if os.path.exists(p):
            df = pd.read_csv(p, sep='\t').set_index('gene')
            df.columns = df.columns.str.replace('-', '.')
            return df
    return None


def svm_cv(X, y, seeds=(42, 43, 44)):
    aucs = []
    for sd in seeds:
        skf = StratifiedKFold(5, shuffle=True, random_state=sd)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = SVC(kernel='rbf', probability=True, class_weight='balanced')
            clf.fit(sc.transform(X[tr]), y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    rows = []
    for cohort in tqdm(COHORTS, desc='cohorts'):
        mut = load_mut(cohort)
        if mut is None:
            continue
        blocks = {n: load_block(d, cohort) for n, d in BLOCKS.items()}
        if any(b is None for b in blocks.values()):
            continue
        common = sorted(set(blocks['UNI2'].index) & set(blocks['CPS'].index) & set(mut.columns))
        if len(common) < 20:
            continue
        genes = [g for g in mut.index if g in DRIVER]
        for gene in genes:
            y = mut.loc[gene, common].values.astype(float)
            if y.sum() < 5 or y.mean() < 0.05 or y.mean() > 0.95:
                continue
            Xi = {n: b.loc[common].values for n, b in blocks.items()}
            configs = {
                'UNI2':  Xi['UNI2'],
                'CPS':   Xi['CPS'],
                'CPSv1': Xi['CPSv1'],
                'UNI2+CPS':   np.hstack([Xi['UNI2'], Xi['CPS']]),
                'UNI2+CPSv1': np.hstack([Xi['UNI2'], Xi['CPSv1']]),
            }
            for name, X in configs.items():
                m, s = svm_cv(X, y)
                rows.append(dict(cohort=cohort, gene=gene, config=name,
                                 mean_auc=m, std_auc=s, n=len(y)))
        pd.DataFrame(rows).to_csv('results_fusion_mutation.csv', index=False)

    df = pd.DataFrame(rows)
    print(df.groupby('config')['mean_auc'].agg(['mean', 'count'])
          .to_string(float_format='%.4f'))
    piv = df.pivot_table(values='mean_auc', index=['cohort', 'gene'], columns='config')
    from scipy.stats import wilcoxon
    for cfg in ['UNI2+CPS', 'UNI2+CPSv1']:
        d = (piv[cfg] - piv['UNI2']).dropna()
        _, p = wilcoxon(d)
        print(f'{cfg} vs UNI2: Δ={d.mean():+.4f} n={len(d)} p={p:.2e}  '
              f'win-rate={float((d>0).mean()):.2f}')
    d2 = (piv['CPS'] - piv['UNI2']).dropna()
    _, p2 = wilcoxon(d2)
    print(f'CPS vs UNI2: Δ={d2.mean():+.4f} p={p2:.2e}')
    df.to_csv('results_fusion_mutation.csv', index=False)


if __name__ == '__main__':
    main()
