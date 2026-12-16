"""model_names.py — one display name per model across the supplementary workbook.

Raw run names (checkpoint / result-table identifiers such as `CPSformer_bne_full_v2_final`)
are mapped to the vocabulary of the manuscript: visual host, architecture, objective and,
only where it matters, the checkpoint (val-selected sensitivity runs) or the recipe (legacy
rows kept for transparency).  `model_key()` returns the key table (display name -> raw names,
host, architecture, objective, checkpoint, role) for sheet S1_Model_key.
"""
import re

HEADS = {'svm': 'RBF-SVM', 'lr': 'logistic regression', 'mlp': 'MLP', 'abmil': 'attention MIL',
         'direct': 'direct softmax'}
SUPERVISED = {  # supervised graph models of the MSI leakage audit (msi_clean_benchmark --part B2)
    'e3_skip': 'Supervised graph model (GAT + skip connections)',
    'e1_noskip': 'Supervised graph model (GAT, no skip connections)',
    'nogat_skip': 'Supervised graph model (no GAT, skip connections)',
}
BASELINES = {'UNI2': 'UNI2', 'GigaPATH': 'GigaPATH', 'GIGAPATH': 'GigaPATH', 'CONCH': 'CONCH', 'CHIEF': 'CHIEF',
             'ResNet50': 'ResNet-50', 'TITAN': 'TITAN',
             'UNI2_mean': 'UNI2 (seam-free region mean)', 'GIGAPATH_mean': 'GigaPATH (seam-free region mean)',
             'CONCH_mean': 'CONCH (seam-free region mean)', 'ResNet50_mean': 'ResNet-50 (seam-free region mean)',
             'cellmean_uni2': 'Cell-mean (UNI2-h crops, untrained)', 'cellmean_distilled': 'Cell-mean (distilled crops, untrained)',
             'clinical_only': 'Clinical covariates only', 'Clinical': 'Clinical covariates only',
             'CPS': 'CPSformer (distilled)', 'UNI2+CPS': 'UNI2 + CPSformer (distilled)',
             'UNI2+CPSformer_E': 'UNI2 + CPSformer-E',
             'UNI2+CPSformer_E_pure_sac': 'UNI2 + UNI2-h: Mean+MLP, pure SAC (δ = 0)',
             'distilled': 'CPSformer (distilled)'}
# core (without host prefix / checkpoint suffix) -> (display, architecture, objective)
DISTILLED = {
    'full_v2': ('CPSformer (distilled)', 'two-scale GAT + Transformer', 'SAC + L_cls'),
    'full_v2_s1': ('CPSformer (distilled), seed 1', 'two-scale GAT + Transformer', 'SAC + L_cls'),
    'full_v2_s2': ('CPSformer (distilled), seed 2', 'two-scale GAT + Transformer', 'SAC + L_cls'),
    'app_only': ('Distilled: Mean+MLP', 'mean pooling + MLP', 'SAC + L_cls'),
    'no_gat': ('Distilled: Transformer only (no GAT)', 'Transformer (no graph)', 'SAC + L_cls'),
    'gcn': ('Distilled: GCN', 'two-scale graph, GCN', 'SAC + L_cls'),
    'sage': ('Distilled: GraphSAGE', 'two-scale graph, GraphSAGE', 'SAC + L_cls'),
    'k1_only': ('Distilled: local scale only (K1)', 'local neighbourhood only', 'SAC + L_cls'),
    'k2_only': ('Distilled: global scale only (K2)', 'ring neighbourhood only', 'SAC + L_cls'),
    'full_v2_noew': ('Distilled: no edge weights', 'two-scale GAT + Transformer, no edge weights', 'SAC + L_cls'),
    'noew': ('Distilled: no edge weights', 'two-scale GAT + Transformer, no edge weights', 'SAC + L_cls'),
    'coord_only': ('Distilled: coordinates only', 'two-scale GAT + Transformer, coordinates only', 'SAC + L_cls'),
    'random_init': ('Distilled: random-init host', 'two-scale GAT + Transformer, random ResNet-18', 'SAC + L_cls'),
    'no_cls': ('Distilled: pure SAC (δ = 0)', 'two-scale GAT + Transformer', 'pure SAC (δ = 0)'),
    'no_sac': ('Distilled: type-only (w_con = 0)', 'two-scale GAT + Transformer', 'type-only (w_con = 0)'),
    'bnrestore': ('Distilled: BN statistics restored', 'two-scale GAT + Transformer', 'SAC + L_cls'),
}
ENH = {
    'enh': ('CPSformer-E', 'two-scale GAT + Transformer', 'SAC + L_cls'),
    'typed': ('CPSformer-E-typed (16-cluster morphotypes)', 'two-scale GAT + Transformer + morphotype embedding', 'SAC + L_cls'),
    'app_only': ('UNI2-h: Mean+MLP', 'mean pooling + MLP', 'SAC + L_cls'),
    'no_gat': ('UNI2-h: Transformer only (no GAT)', 'Transformer (no graph)', 'SAC + L_cls'),
    'no_cls': ('UNI2-h: full stack, pure SAC (δ = 0)', 'two-scale GAT + Transformer', 'pure SAC (δ = 0)'),
    'app_only_no_cls': ('UNI2-h: Mean+MLP, pure SAC (δ = 0)', 'mean pooling + MLP', 'pure SAC (δ = 0)'),
    'no_sac': ('UNI2-h: full stack, type-only (w_con = 0)', 'two-scale GAT + Transformer', 'type-only (w_con = 0)'),
}
LEGACY_DISTILLED = {  # earlier (pre --bn_eval) recipe rows kept for transparency
    'CPSformer_full_v2': 'full_v2', 'CPSformer_full_v2_noew': 'full_v2_noew', 'CPSformer_coord_only': 'coord_only',
    'CPSformer_gcn': 'gcn', 'CPSformer_sage': 'sage', 'CPSformer_k1_only': 'k1_only', 'CPSformer_k2_only': 'k2_only',
    'CPSformer_random_init': 'random_init', 'full_v2_bnrestore': 'bnrestore', 'full_v2_noew': 'full_v2_noew',
    'coord_only': 'coord_only', 'gcn': 'gcn', 'sage': 'sage', 'k1_only': 'k1_only', 'k2_only': 'k2_only',
    'random_init': 'random_init',
}
V1 = {'CPSformer': 'CPSformer', 'CPSformer_legacy_zero': 'CPSformer'}
CLINICAL_ALIAS = {  # clinical-benchmark tables use shorter identifiers
    'CPSformer_v2': 'CPSformer_bne_full_v2_final', 'CPSformer_E': 'CPSformer_enh',
    'CPSformer_E_app_only': 'CPSformer_enh_app_only_final', 'CPSformer_E_pure_sac': 'CPSformer_enh_app_only_no_cls_final',
    'CPSformer_E_no_cls': 'CPSformer_enh_no_cls_final', 'CPSformer_E_frozen': 'CPSformer_enh',
    'UNI2_cellmean': 'cellmean_uni2',
}
# comparison labels of S19b_enh_paired
COMPARE = {'vs_distilled': 'vs CPSformer (distilled)', 'vs_UNI2': 'vs UNI2', 'vs_ResNet50': 'vs ResNet-50',
           'fused_minus_clinical': 'fused with clinical covariates − clinical covariates only',
           'full_vs_mean_sac_cls': 'full stack − Mean+MLP (SAC + L_cls)',
           'full_vs_mean_pure_sac': 'full stack − Mean+MLP (pure SAC)',
           'sac_cls_vs_pure_sac': 'Mean+MLP (SAC + L_cls) − Mean+MLP (pure SAC)',
           'cellmean_vs_pure_sac': 'cell mean − Mean+MLP (pure SAC)',
           'cellmean_vs_sac_cls': 'cell mean − Mean+MLP (SAC + L_cls)',
           'UNI2 cell-crop family': 'UNI2-h cell-crop family'}

KEY_ROWS = {}   # raw -> dict(display, host, arch, obj, ckpt, role), filled by display()


def _parts(raw):
    """-> (host, core, ckpt, recipe, display-extra) for a raw run name."""
    r = CLINICAL_ALIAS.get(raw, raw)
    if r in BASELINES:
        return None
    if r in SUPERVISED:
        return ('supervised', r, 'n/a', 'nested', '')
    ckpt, recipe = 'final epoch', 'corrected (--bn_eval)'
    if r.endswith('_bestval'):
        ckpt = 'val-selected (epoch 0)'
    r = re.sub(r'_(bestval|final)$', '', r)
    if r in LEGACY_DISTILLED:
        return ('distilled', LEGACY_DISTILLED[r], ckpt, 'legacy (BN drift)', '')
    if r in V1:
        return ('distilled', 'full_v2', ckpt, 'SCLS v1', ' [SCLS v1 model]')
    if r.startswith('CPSformer_bne_') or r.startswith('bne_'):
        return ('distilled', r.split('_', 2)[2] if r.startswith('CPSformer_') else r[4:], ckpt, recipe, '')
    if r.startswith('CPSformer_enh') or r.startswith('enh_'):
        core = r[len('CPSformer_enh'):] if r.startswith('CPSformer_enh') else r[4:]
        core = core.lstrip('_') or 'enh'
        core = 'typed' if core == 'typed' else core
        if core == '':
            core = 'enh'
        return ('uni2', core, ckpt, recipe, '')
    raise KeyError(f'unknown model name: {raw}')


def display(raw):
    raw = str(raw)
    if CLINICAL_ALIAS.get(raw, raw) in BASELINES:
        return BASELINES[CLINICAL_ALIAS.get(raw, raw)]
    if raw in COMPARE:
        return COMPARE[raw]
    if '/' in raw and raw.split('/')[0] not in ('',) and raw.split('/', 1)[1] in HEADS:
        model, head = raw.split('/', 1)
        return f'{display(model)} · {HEADS[head]}'
    if ' vs ' in raw:
        return ' vs '.join(display(x) for x in raw.split(' vs '))
    if '_vs_' in raw:                                             # S10c comparison labels: A_vs_B
        return ' vs '.join(display(x) for x in raw.split('_vs_'))
    if raw.startswith('vs '):                                     # S19b comparison labels
        return 'vs ' + display(raw[3:])
    if raw == 'UNI2+CPS minus UNI2':
        return 'UNI2 + CPSformer (distilled) − UNI2'
    host, core, ckpt, recipe, extra = _parts(raw)
    if host == 'supervised':
        d, arch, obj = SUPERVISED[core], 'supervised graph model (FM-CPSformer-MSI)', 'supervised MSI-H classification'
        host = 'ResNet-18 (legacy supervised model)'
    elif host == 'distilled':
        d, arch, obj = DISTILLED[core]
        host = 'distilled ResNet-18'
    else:
        d, arch, obj = ENH[core]
        host = 'UNI2-h'
    role = ('audit (supervised MSI arms)' if core in SUPERVISED else
            'main' if recipe.startswith('corrected') and ckpt == 'final epoch' else
            'sensitivity (val-selected checkpoint)' if recipe.startswith('corrected') else 'archive')
    d_full = d + (' [val-selected ckpt]' if ckpt.startswith('val-selected') else '') + (' [legacy recipe]' if recipe.startswith('legacy') else '') + extra
    if raw in ('CPSformer_v2', 'CPSformer_E', 'CPSformer_E_app_only', 'CPSformer_E_pure_sac', 'CPSformer_E_no_cls'):
        role = 'main'
    KEY_ROWS[raw] = dict(display=d_full, host=host, architecture=arch, objective=obj, checkpoint=ckpt, recipe=recipe, role=role)
    return d_full


def model_key_table():
    """Aggregate KEY_ROWS by display name: display, raw names, host, architecture, objective, checkpoint, recipe, role."""
    agg = {}
    for raw, info in KEY_ROWS.items():
        d = info['display']
        if d not in agg:
            agg[d] = dict(Display_name=d, Raw_run_names=[], Visual_host=info['host'], Architecture=info['architecture'],
                          Objective=info['objective'], Checkpoint=info['checkpoint'], Recipe=info['recipe'], Role=info['role'])
        agg[d]['Raw_run_names'].append(raw)
    rows = []
    for d, v in agg.items():
        rows.append(dict(Display_name=d, Raw_run_names='; '.join(sorted(set(v['Raw_run_names']))),
                         Visual_host=v['Visual_host'], Architecture=v['Architecture'], Objective=v['Objective'],
                         Checkpoint=v['Checkpoint'], Recipe=v['Recipe'], Role=v['Role']))
    order = {'main': 0, 'sensitivity (val-selected checkpoint)': 1, 'audit (supervised MSI arms)': 2, 'archive': 3}
    rows.sort(key=lambda r: (order[r['Role']], r['Visual_host'], r['Display_name']))
    return rows
