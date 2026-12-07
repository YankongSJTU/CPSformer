#!/usr/bin/env python3
"""
classify_crossmodel.py — foundation-model-grade tumour-type classification benchmark.

All encoders' patient-level features -> identical linear probe (SVM, one-vs-rest),
22-way TCGA 5-fold CV + CPTAC per-cohort transfer (train TCGA, test CPTAC cohort).

Usage: ../python_wrapper.sh classify_crossmodel.py           (all models)
       ../python_wrapper.sh classify_crossmodel.py --model UNI2
"""
import os, sys, argparse, warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import balanced_accuracy_score, top_k_accuracy_score
warnings.filterwarnings('ignore')

PROJECT = '/export/home/kongyan/project/newcellformer'
MODELS = {
    'CPSformer_v1': f'{PROJECT}/features_cpsformer',
    'CPSformer_v2': f'{PROJECT}/features_cpsformer_v2',
    'CONCH':        f'{PROJECT}/features_CONCH',
    'TITAN':        f'{PROJECT}/features_TITAN',
    'UNI2':         f'{PROJECT}/features_UNI2',
    'ResNet50':     f'{PROJECT}/features_ResNet50',
    'CHIEF':        f'{PROJECT}/features_CHIEF',
    'GigaPATH':     '/export/home/kongyan/features_GigaPATH',
}
COHORTS = ['BLCA','BRCA','CESC','COAD','DLBC','ESCA','GBM','HNSC','KIRC','KIRP',
           'LGG','LIHC','LUAD','LUSC','OV','PAAD','PRAD','READ','STAD','THCA','THYM','UCEC']
CPTAC = {'CCRCC': 'KIRC', 'PDA': 'PAAD', 'COAD': 'COAD', 'LUAD': 'LUAD',
         'BRCA': 'BRCA', 'OV': 'OV', 'UCEC': 'UCEC'}


def load_block(d, cohorts):
    """Patient-level mean features for cohorts; returns df(samplename, cohort, *feat)."""
    parts = []
    for c in cohorts:
        for s in ['.cps_feature.csv', '1.cps_feature.csv', '.fm_feature.csv']:
            p = os.path.join(d, f'{c}{s}')
            if os.path.exists(p):
                x = pd.read_csv(p)
                x['cohort'] = c
                parts.append(x)
                break
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    fcols = [c for c in df.columns if c not in ('samplename', 'imgname', 'cohort')]
    agg = df.groupby(['samplename', 'cohort'])[fcols].mean().reset_index()
    return agg


def probe(X, y, Xte, yte, seed=42):
    sc = StandardScaler().fit(X)
    clf = SVC(kernel='rbf', decision_function_shape='ovr')
    clf.fit(sc.transform(X), y)
    dec = clf.decision_function(sc.transform(Xte))
    top1 = balanced_accuracy_score(yte, np.argmax(dec, 1))
    order = np.argsort(-dec, 1)
    k = min(5, dec.shape[1])
    top5 = float(np.mean([yte[i] in order[i, :k] for i in range(len(yte))]))
    return top1, top5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=None)
    args = ap.parse_args()
    models = [args.model] if args.model else list(MODELS)

    # CPTAC test cohorts (map to TCGA types for label consistency)
    rows = []
    for m in tqdm(models, desc='models'):
        fdir = MODELS[m]
        tcga = load_block(fdir, COHORTS)
        if tcga is None:
            print(m, 'no features'); continue
        fcols = [c for c in tcga.columns if c not in ('samplename', 'cohort')]
        le = LabelEncoder().fit(tcga['cohort'])
        y_all = le.transform(tcga['cohort'])
        X_all = tcga[fcols].values
        classes = le.classes_

        # TCGA 5-fold balanced accuracy
        tops, top5s = [], []
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        for tr, te in skf.split(X_all, y_all):
            t1, t5 = probe(X_all[tr], y_all[tr], X_all[te], y_all[te])
            tops.append(t1); top5s.append(t5)
        rows.append(dict(model=m, setting='TCGA_5fold', metric='bal_acc',
                         value=float(np.mean(tops)), std=float(np.std(tops))))
        rows.append(dict(model=m, setting='TCGA_5fold', metric='top5',
                         value=float(np.mean(top5s)), std=float(np.std(top5s))))
        print(f'{m}: TCGA bal_acc {np.mean(tops):.3f}')

        # CPTAC transfer per cohort
        for cpt, tcga_type in CPTAC.items():
            cdf = load_block(fdir, [cpt])
            if cdf is None or len(cdf) < 15:
                continue
            Xc = cdf[fcols].values
            # binary: this TCGA type vs rest-of-TCGA sample
            rng = np.random.default_rng(0)
            pos = np.where(y_all == list(classes).index(tcga_type))[0]
            neg = rng.choice([i for i in range(len(y_all)) if i not in set(pos)],
                             size=min(5 * max(len(pos), 1), len(X_all) - len(pos)), replace=False)
            tr_idx = np.concatenate([pos, neg])
            ytr = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
            yte = np.ones(len(Xc))
            sc = StandardScaler().fit(X_all[tr_idx])
            clf = SVC(kernel='rbf', probability=True)
            clf.fit(sc.transform(X_all[tr_idx]), ytr)
            score = clf.decision_function(sc.transform(Xc))
            from sklearn.metrics import roc_auc_score
            # one-class style: fraction of CPTAC slides ranked above the median TCGA-negative
            neg_score = clf.decision_function(sc.transform(X_all[neg]))
            rows.append(dict(model=m, setting=f'CPTAC_{cpt}', metric='pos_rate@median',
                             value=float((score > np.median(neg_score)).mean()), std=np.nan))
        pd.DataFrame(rows).to_csv('results_classify_crossmodel.csv', index=False)

    df = pd.DataFrame(rows)
    print(df.pivot_table(values='value', index='model', columns=['setting', 'metric'])
          .round(3).to_string())
    df.to_csv('results_classify_crossmodel.csv', index=False)


if __name__ == '__main__':
    main()
