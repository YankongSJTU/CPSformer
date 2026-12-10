#!/usr/bin/env python3
"""
survival_threeway.py — Reviewer 1.8 re-analysis.

Three-way survival comparison for every feature extractor:
  mode='clin'  : 7 clinical covariates only        (baseline prognostic value)
  mode='img'   : image features only (PCA-10)      (independent image value)
  mode='both'  : clinical + image features         (incremental value)

Identical evaluation to the submitted pipeline: RSF(n_estimators=500,
min_samples_leaf=5), 5 seeds x 5 stratified folds, C-index on held-out folds.
Adds paired per-cohort deltas (both - clin) and a Wilcoxon signed-rank test
across cohorts for the incremental value of each extractor.

Usage (GPU6, cpu):
    cd /export/home/kongyan/project/cellformer2/revision
    ../../cellformer2/python_wrapper.sh survival_threeway.py --endpoint dss
    ../../cellformer2/python_wrapper.sh survival_threeway.py --endpoint os
"""
import os, sys, warnings, re, argparse, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from sksurv.exceptions import NoComparablePairException
from scipy.stats import wilcoxon
from tqdm import tqdm
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings('ignore')

PROJECT_DIR = '/export/home/kongyan/project/newcellformer'
SURVIVAL_DIR_DSS = f'{PROJECT_DIR}/survival_dss'
# Both endpoints live in survival_dss/ ({cohort}.dss.survival.csv and
# {cohort}.os.survival.csv). The old default (survival/) is empty — the
# script then silently skips every cohort in ~5 s and saves the input
# unchanged, which looks like a completed run.
SURVIVAL_DIR_OS = f'{PROJECT_DIR}/survival_dss'
CLINICAL_DIR = '/data1/TumorGroup/DATA/public_database/TCGA/clinical'
PCA_DIM = 10

MODEL_DIRS = {
    'CPSformer_v1': f'{PROJECT_DIR}/features_cpsformer',
    'CPSformer_v2': f'{PROJECT_DIR}/features_cpsformer_v2',
    'CONCH':        f'{PROJECT_DIR}/features_CONCH',
    'TITAN':        f'{PROJECT_DIR}/features_TITAN',
    'UNI2':         f'{PROJECT_DIR}/features_UNI2',
    'ResNet50':     f'{PROJECT_DIR}/features_ResNet50',
    'CHIEF':        f'{PROJECT_DIR}/features_CHIEF',
    'GigaPATH':     '/export/home/kongyan/features_GigaPATH',
}

ALL_COHORTS = [
    'BLCA', 'BRCA', 'CESC', 'COAD', 'DLBC', 'ESCA', 'GBM', 'HNSC',
    'KIRC', 'KIRP', 'LGG', 'LIHC', 'LUAD', 'LUSC', 'OV',
    'PAAD', 'PRAD', 'READ', 'STAD', 'THCA', 'THYM', 'UCEC'
]

STAGE_MAPS = {
    'default': {
        'stage i': 1, 'stage ia': 1, 'stage ib': 1, 'stage is': 1,
        'stage ii': 2, 'stage iia': 2, 'stage iib': 2, 'stage iic': 2,
        'stage iii': 3, 'stage iiia': 3, 'stage iiib': 3, 'stage iiic': 3,
        'stage iv': 4, 'stage iva': 4, 'stage ivb': 4, 'stage ivc': 4,
        'stage i-ii': 1.5, 'stage i or ii': 1.5,
        'stage ii-iii': 2.5, 'stage ii or iii': 2.5,
    },
    'GBM': {'g2': 2, 'g3': 3, 'g4': 4, 'gbm': 4},
    'LGG': {'g2': 2, 'g3': 3, 'lower grade': 2},
    'DLBC': {'stage i': 1, 'stage ii': 2, 'stage iii': 3, 'stage iv': 4,
             'stage ie': 1, 'stage iie': 2, 'stage iiie': 3, 'stage ies': 1},
}
CLIN_COLS = ['age', 'gender_male', 'stage_num', 'grade_num', 't_stage', 'n_stage', 'm_stage']


def parse_gdac_clinical(cohort):
    gdac_dir = os.path.join(
        CLINICAL_DIR, f"gdac.broadinstitute.org_{cohort}.Merge_Clinical.Level_1.2016071500.0.0")
    clin_file = os.path.join(gdac_dir, f"{cohort}.merged_only_clinical_clin_format.txt")
    if not os.path.exists(clin_file):
        return None
    field_data = {}
    with open(clin_file, 'r') as f:
        f.readline()
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            field_data[parts[0]] = parts[1:]
    if 'patient.bcr_patient_barcode' not in field_data:
        return None
    barcodes = field_data['patient.bcr_patient_barcode']
    records = []
    for i in range(len(barcodes)):
        rec = {'samplename': barcodes[i].upper()}
        for field, values in field_data.items():
            if field == 'patient.bcr_patient_barcode':
                continue
            if i < len(values):
                rec[field] = values[i]
        records.append(rec)
    return pd.DataFrame(records)


def parse_stage(s, cohort):
    s = s.strip().lower()
    if not s or s in ('na', 'nx', 'unknown', ''):
        return np.nan
    stage_map = STAGE_MAPS.get(cohort, STAGE_MAPS['default'])
    if s in stage_map:
        return stage_map[s]
    for key, val in stage_map.items():
        if key in s or s in key:
            return val
    m = re.search(r'stage\s*(i{1,4}v?)', s)
    if m:
        return {'i': 1, 'ii': 2, 'iii': 3, 'iv': 4}.get(m.group(1), np.nan)
    return np.nan


def parse_grade(s):
    s = s.strip().lower()
    if not s or s in ('na', 'unknown', ''):
        return np.nan
    m = re.search(r'g(\d)|grade\s*(\d)|(\d)', s)
    if m:
        for g in m.groups():
            if g:
                return int(g)
    return np.nan


def extract_clinical(clin_df, cohort):
    if clin_df is None or len(clin_df) == 0:
        return None
    features = []
    for _, row in clin_df.iterrows():
        rec = {'samplename': row['samplename']}
        age = row.get('patient.age_at_initial_pathologic_diagnosis', '')
        try:
            rec['age'] = float(age) if age and age != 'NA' else np.nan
        except Exception:
            rec['age'] = np.nan
        rec['gender_male'] = 1 if str(row.get('patient.gender', '')).lower() == 'male' else 0
        rec['stage_num'] = parse_stage(str(row.get('patient.stage_event.pathologic_stage', '')), cohort)
        rec['grade_num'] = parse_grade(str(row.get('patient.neoplasm_histologic_grade', '')))
        t = str(row.get('patient.stage_event.tnm_categories.pathologic_categories.pathologic_t', '')).lower()
        n = str(row.get('patient.stage_event.tnm_categories.pathologic_categories.pathologic_n', '')).lower()
        m = str(row.get('patient.stage_event.tnm_categories.pathologic_categories.pathologic_m', '')).lower()
        rec['t_stage'] = np.nan if not re.search(r't(\d)', t) else int(re.search(r't(\d)', t).group(1))
        rec['n_stage'] = np.nan if not re.search(r'n(\d)', n) else int(re.search(r'n(\d)', n).group(1))
        rec['m_stage'] = np.nan
        if 'm0' in m:
            rec['m_stage'] = 0
        elif 'm1' in m:
            rec['m_stage'] = 1
        features.append(rec)
    df = pd.DataFrame(features)
    for col in CLIN_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df


def load_features(features_dir, cohort):
    suffixes = ['.cps_feature.csv', '1.cps_feature.csv', '.fm_feature.csv']
    df = None
    for s in suffixes:
        fpath = os.path.join(features_dir, f'{cohort}{s}')
        if os.path.exists(fpath):
            _df = pd.read_csv(fpath)
            df = _df if df is None else pd.concat([df, _df], ignore_index=True)
    if df is None:
        return None
    feature_cols = [c for c in df.columns if c not in ('samplename', 'imgname')]
    return df.groupby('samplename')[feature_cols].mean().reset_index()


def make_struct(times, events):
    return np.array([(bool(e), t) for e, t in zip(events, times)],
                    dtype=[('event', '?'), ('time', '<f8')])


def eval_mode(X_img, X_clin, times, events, mode):
    """Returns list of held-out C-indices over 5 seeds x 5 folds."""
    event_int = events.astype(int)
    all_cis = []
    for seed in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 42)
        for train_idx, test_idx in skf.split(X_img, event_int):
            if mode == 'clin':
                X_tr, X_te = X_clin[train_idx], X_clin[test_idx]
            else:
                scaler = StandardScaler()
                X_tr_img = scaler.fit_transform(X_img[train_idx])
                X_te_img = scaler.transform(X_img[test_idx])
                actual_dim = min(PCA_DIM, X_tr_img.shape[0] - 1, X_tr_img.shape[1])
                if actual_dim < 3:
                    return None
                pca = PCA(n_components=actual_dim, random_state=seed)
                X_tr_pca = pca.fit_transform(X_tr_img)
                X_te_pca = pca.transform(X_te_img)
                if mode == 'img':
                    X_tr, X_te = X_tr_pca, X_te_pca
                else:  # both
                    X_tr = np.hstack([X_tr_pca, X_clin[train_idx]])
                    X_te = np.hstack([X_te_pca, X_clin[test_idx]])
            y_tr = make_struct(times[train_idx], events[train_idx])
            y_te = make_struct(times[test_idx], events[test_idx])
            if y_te['event'].sum() == 0:
                continue
            try:
                rsf = RandomSurvivalForest(
                    n_estimators=500, min_samples_leaf=5,
                    max_features='sqrt', random_state=seed, n_jobs=8)
                rsf.fit(X_tr, y_tr)
                pred = rsf.predict(X_te)
                all_cis.append(
                    concordance_index_censored(y_te['event'], y_te['time'], pred)[0])
            except (NoComparablePairException, Exception):
                continue
    return all_cis if all_cis else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--endpoint', choices=['dss', 'os'], default='dss')
    ap.add_argument('--out', default=None)
    ap.add_argument('--surv_dir', default=None)
    ap.add_argument('--models', default=None,
                    help='comma-separated subset of models (default: all in MODEL_DIRS)')
    ap.add_argument('--cohorts', default=None,
                    help='comma-separated subset, e.g. PRAD,THCA (default: all)')
    opt = ap.parse_args()
    model_items = ([(m, MODEL_DIRS[m]) for m in opt.models.split(',')]
                    if opt.models else list(MODEL_DIRS.items()))

    cohorts = opt.cohorts.split(',') if opt.cohorts else ALL_COHORTS
    surv_dir = opt.surv_dir or (SURVIVAL_DIR_DSS if opt.endpoint == 'dss' else SURVIVAL_DIR_OS)
    out = opt.out or f'./results_survival_threeway_{opt.endpoint}.csv'
    print(f"endpoint={opt.endpoint} surv_dir={surv_dir} cohorts={cohorts}")

    # append mode: keep rows from previous partial runs, skip completed combos
    rows = []
    done_keys = set()
    if os.path.exists(out):
        try:
            prev = pd.read_csv(out)
            rows = prev.to_dict('records')
            def _mode(r):
                m = r.get('mode')
                return m if isinstance(m, str) else 'clin'
            done_keys = {(r['model'], _mode(r), r['cohort']) for r in rows}
            print(f'append mode: {len(rows)} existing rows, skipping done combos')
        except Exception:
            pass

    clinical_cache = {}
    for cohort in tqdm(cohorts, desc='cohorts'):
        if cohort not in clinical_cache:
            clinical_cache[cohort] = extract_clinical(
                parse_gdac_clinical(cohort), cohort)

        # clinical-only evaluated once per cohort (identical across models)
        clin_rows_done = ('clinical_only', 'clin', cohort) in done_keys

        for model_name, features_dir in model_items:
            if (model_name, 'img', cohort) in done_keys and \
               (model_name, 'both', cohort) in done_keys:
                continue
            feat_df = load_features(features_dir, cohort)
            if feat_df is None:
                continue
            spath = os.path.join(surv_dir, f'{cohort}.{opt.endpoint}.survival.csv') \
                if opt.endpoint == 'dss' else os.path.join(surv_dir, f'{cohort}.os.survival.csv')
            if not os.path.exists(spath):
                spath = os.path.join(surv_dir, f'{cohort}.survival.csv')
            if not os.path.exists(spath):
                continue
            surv_df = pd.read_csv(spath)
            common = set(feat_df['samplename']) & set(surv_df['samplename'])
            if len(common) < 15 or len(surv_df) < 20:
                continue
            clin = clinical_cache[cohort]
            if clin is None:
                continue

            feature_cols = [c for c in feat_df.columns if c != 'samplename']
            merged = pd.merge(
                feat_df[feat_df['samplename'].isin(common)],
                surv_df[surv_df['samplename'].isin(common)], on='samplename')
            merged = pd.merge(merged, clin, on='samplename', how='left')
            avail = [c for c in CLIN_COLS if c in merged.columns]
            if not avail:
                continue

            times = merged['time'].values.astype(np.float32)
            events = merged['status'].values.astype(np.float32)
            if events.sum() < 3 or len(merged) < 20:
                continue
            X_img = merged[feature_cols].values
            X_clin = np.nan_to_num(merged[avail].values, nan=0.0)

            # clinical-only once per cohort
            if not clin_rows_done:
                cis = eval_mode(X_img, X_clin, times, events, 'clin')
                if cis:
                    rows.append(dict(endpoint=opt.endpoint, model='clinical_only',
                                     cohort=cohort, n=len(merged), events=int(events.sum()),
                                     mean_cindex=np.mean(cis), std_cindex=np.std(cis),
                                     n_folds=len(cis)))
                clin_rows_done = True

            for mode in ('img', 'both'):
                cis = eval_mode(X_img, X_clin, times, events, mode)
                if cis:
                    rows.append(dict(endpoint=opt.endpoint, model=model_name, mode=mode,
                                     cohort=cohort, n=len(merged), events=int(events.sum()),
                                     mean_cindex=np.mean(cis), std_cindex=np.std(cis),
                                     n_folds=len(cis)))
            print(f"  {cohort} {model_name} done", flush=True)

        pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\nsaved {out}  ({len(df)} rows)")

    # ── summary: mean C-index per (model, mode) + incremental-value test ──
    piv = df.pivot_table(values='mean_cindex', index=['model', 'mode'],
                         columns='cohort', aggfunc='mean')
    summary = df.groupby(['model', 'mode'])['mean_cindex'].agg(['mean', 'std', 'count'])
    print('\n=== mean C-index per model/mode ===')
    print(summary.to_string(float_format='%.4f'))

    # incremental value: delta(both - clinical_only) per cohort, Wilcoxon
    clin_row = {r['cohort']: r['mean_cindex'] for _, r in
                df[(df.model == 'clinical_only')].iterrows()}
    deltas = {}
    for m, g in df[df['mode'] == 'both'].groupby('model'):
        d = [r['mean_cindex'] - clin_row[r['cohort']]
             for _, r in g.iterrows() if r['cohort'] in clin_row]
        if len(d) >= 5:
            try:
                stat, p = wilcoxon(d)
            except Exception:
                stat, p = np.nan, np.nan
            deltas[m] = dict(mean_delta=np.mean(d), median_delta=np.median(d),
                             n_cohorts=len(d), wilcoxon_p=p)
    print('\n=== incremental value over clinical-only (both - clin) ===')
    for m, d in deltas.items():
        print(f"  {m:<16} Δ={d['mean_delta']:+.4f}  median={d['median_delta']:+.4f}  "
              f"n={d['n_cohorts']}  Wilcoxon p={d['wilcoxon_p']:.2e}")
    with open(out.replace('.csv', '_incremental.json'), 'w') as f:
        json.dump(deltas, f, indent=2)


if __name__ == '__main__':
    main()
