"""Conference version: the A3 protocols (P1-P3, strata) with frozen foundation-model baselines added.

Every method is trained on exactly the same clips and splits as in a3/experiments.py, with the same rule for the
decision threshold (percentile of out-of-fold scores of the training reals, fixed before testing).

Methods
  D3            training-free base detector (Zheng et al., ICCV 2025), no fitting
  CLIP-LP       frozen CLIP ViT-B/16, mean of 8 frame embeddings, linear probe (UnivFD-style, Ojha et al. 2023)
  CLIP-Delta    CLIP mean embedding + mean |frame-to-frame difference| (frame-consistency cue, DeCoF-style)
  DINOv2-LP     frozen DINOv2-B CLS token, mean of 8 frames, linear probe
  X-CLIP-LP     frozen X-CLIP-B/16 video embedding (the D3 encoder), linear probe
  SNC           proposed: 8 sensor-noise consistency features, logistic regression (= Noise-LR of A3)
  D3+SNC        D3 scores + SNC (= D3-N of A3), reported as a fusion variant
  CLIP+SNC      late fusion: out-of-fold CLIP-LP score + SNC features
"+cam" variants add camera-original reals of the VISION training devices to training (all methods alike).

Linear probes on embeddings: standardisation + L2 logistic regression, C chosen from {1e-3, 1e-2, 1e-1, 1} by
3-fold AUC on the training set only. Run (thesis venv, from genai_a2_d3/):
    python conference_paper/code/conference_experiments.py --clips <a3_clips>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'a3'))
import experiments as ex  # noqa: E402

RES = HERE / 'results'
TAB = RES / 'tables'
TAB.mkdir(parents=True, exist_ok=True)
NOISE, D3F, GENS = ex.NOISE, ex.D3F, ex.GENS
EMB_KINDS = {'CLIP-LP': 'clip', 'CLIP-Delta': 'clipd', 'DINOv2-LP': 'dino', 'X-CLIP-LP': 'xclip'}
FPRS = (1, 5, 10)
CV5 = StratifiedKFold(5, shuffle=True, random_state=0)


# ------------------------------------------------------------------ data
def load(cond):
    df = ex.load(cond).reset_index(drop=True)
    e = np.load(RES / f'emb_{cond}.npz')
    key = {(s, t): i for i, (s, t) in enumerate(zip(e['subset'], e['stem']))}
    idx = np.array([key.get((s, t), -1) for s, t in zip(df.subset, df.stem)])
    n_miss = int((idx < 0).sum())
    df = df[idx >= 0].reset_index(drop=True)
    idx = idx[idx >= 0]
    clip = e['clip'][idx].astype(np.float32)
    emb = {'clip': clip.mean(1),
           'clipd': np.hstack([clip.mean(1), np.abs(np.diff(clip, axis=1)).mean(1)]),
           'dino': e['dino'][idx].astype(np.float32).mean(1),
           'xclip': e['xclip'][idx].astype(np.float32)}
    return df, emb, n_miss


def hd_model():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=[1e-3, 1e-2, 1e-1, 1], cv=3, scoring='roc_auc', class_weight='balanced', max_iter=3000))


def lo_model():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))


class Method:
    """Fits one detector on a training frame; returns test scores and fixed thresholds (1/5/10 % FPR)."""

    def __init__(self, name, emb=None, feats=None, stack=None):
        self.name, self.emb, self.feats, self.stack = name, emb, feats, stack

    def X(self, d, E, rows):
        parts = []
        if self.emb:
            parts.append(E[self.emb][rows])
        if self.feats:
            parts.append(d.loc[rows, self.feats].to_numpy(float))
        return np.hstack(parts)

    def fit_predict(self, d, E, tr, tests):
        y = d.loc[tr, 'label'].to_numpy()
        if self.name == 'D3':
            s_tr = d.loc[tr, 'd3'].to_numpy()
            return [d.loc[t, 'd3'].to_numpy() for t in tests], self._thr(s_tr, y)
        if self.stack:                                   # late fusion: OOF embedding score + noise features
            Xe = E[self.stack][tr]
            oof = cross_val_predict(hd_model(), Xe, y, cv=CV5, method='decision_function')
            me = hd_model().fit(Xe, y)
            Xtr = np.c_[d.loc[tr, self.feats].to_numpy(float), oof]
            Xte = [np.c_[d.loc[t, self.feats].to_numpy(float), me.decision_function(E[self.stack][t])]
                   for t in tests]
            mk = lo_model
        else:
            Xtr = self.X(d, E, tr)
            Xte = [self.X(d, E, t) for t in tests]
            mk = hd_model if self.emb else lo_model
        oof = cross_val_predict(mk(), Xtr, y, cv=CV5, method='decision_function')
        m = mk().fit(Xtr, y)
        return [m.decision_function(x) for x in Xte], self._thr(oof, y)

    @staticmethod
    def _thr(s, y):
        return {f: np.percentile(s[y == 0], 100 - f) for f in FPRS}


METHODS = [Method('D3'), Method('CLIP-LP', emb='clip'), Method('CLIP-Delta', emb='clipd'),
           Method('DINOv2-LP', emb='dino'), Method('X-CLIP-LP', emb='xclip'),
           Method('SNC', feats=NOISE), Method('D3+SNC', feats=NOISE + D3F),
           Method('CLIP+SNC', feats=NOISE, stack='clip')]


def p2_rows(df):
    tw, tc, te = ex.p2_sets(df)
    return tw.index.to_numpy(), tc.index.to_numpy(), te.index.to_numpy()


# ------------------------------------------------------------------ P1
def p1(df, E):
    gb = df[df.subset.str.startswith('gb_')]
    rows, ci = [], []
    for g in GENS:
        tr = gb[(gb.split == 'train') & (gb.subset != f'gb_{g}')].index.to_numpy()
        te = gb[(gb.split == 'test') & gb.subset.isin(['gb_real', f'gb_{g}'])].index.to_numpy()
        y = df.loc[te, 'label'].to_numpy()
        r = {'Generator': ex.GEN_NAMES[g]}
        sc = {}
        for m in METHODS:
            (s,), _ = m.fit_predict(df, E, tr, [te])
            sc[m.name] = s
            r[m.name] = ex.auc(y, s)
        lo, hi = ex.boot_ci(y, sc['SNC'])
        r['SNC CI'] = f'{lo:.1f}-{hi:.1f}'
        best = max([k for k in EMB_KINDS], key=lambda k: r[k])
        r['best baseline'] = best
        r['dAUC SNC-best'], _, r['p SNC vs best'] = ex.delong(y, sc[best], sc['SNC'])
        rows.append(r)
        print('P1', g, {k: round(v, 1) for k, v in r.items() if isinstance(v, float)}, flush=True)
    t = pd.DataFrame(rows)
    mean = {'Generator': 'Mean', **{m.name: t[m.name].mean() for m in METHODS}}
    t = pd.concat([t, pd.DataFrame([mean])], ignore_index=True)
    t.to_csv(TAB / 'c_p1_logo.csv', index=False)
    return t


# ------------------------------------------------------------------ P2 (+ P3 with the same fitted models)
def p2_p3(dfs, Es):
    df, E = dfs['crf23'], Es['crf23']
    tw, tc, te = p2_rows(df)
    y = df.loc[te, 'label'].to_numpy()
    rows, scores, fitted = [], {}, {}
    # P3 test sets: P2 test clips re-encoded (matched by subset/stem) and VISION shared copies (reals)
    p3_sets = {}
    key = df.loc[te, ['subset', 'stem']].apply(tuple, axis=1)
    for cond in ('crf28', 'crf35'):
        d2 = dfs[cond]
        _, _, te2 = ex.p2_sets(d2)
        p3_sets[cond] = te2.index.to_numpy()
    shared = {nm: df[(df.subset == sub) & (df.vision_split == 'test')].index.to_numpy()
              for sub, nm in [('vision', 'native'), ('vision_wa', 'WhatsApp'), ('vision_yt', 'YouTube')]}
    p3, sh = [], []
    for train_name, tr in [('web', tw), ('cam', tc)]:
        for m in METHODS:
            if m.name == 'D3' and train_name == 'cam':
                continue
            name = m.name if train_name == 'web' else m.name + '+cam'
            tests = [te] + list(shared.values())
            outs, thr = m.fit_predict(df, E, tr, tests)
            s = outs[0]
            scores[name] = (s, thr)
            r = {'Method': name, 'AUC': ex.auc(y, s)}
            lo, hi = ex.boot_ci(y, s)
            r['CI'] = f'{lo:.1f}-{hi:.1f}'
            for f in FPRS:
                r[f'TPR@{f}'] = 100 * (s[y == 1] > thr[f]).mean()
                r[f'FPR@{f}'] = 100 * (s[y == 0] > thr[f]).mean()
            vis = (df.loc[te, 'subset'] == 'vision').to_numpy() | (y == 1)
            flo = (df.loc[te, 'subset'] == 'floreview').to_numpy() | (y == 1)
            r['AUC VISION'], r['AUC FloreView'] = ex.auc(y[vis], s[vis]), ex.auc(y[flo], s[flo])
            rows.append(r)
            # shared copies: FPR at the 5 % threshold
            sh.append({'Method': name, **{nm: 100 * (o > thr[5]).mean() for nm, o in zip(shared, outs[1:])}})
            # re-encoding: refit is not needed; apply the same model to CRF 28/35 test clips
            rr = {'Method': name, 'CRF 23': r['AUC']}
            for cond in ('crf28', 'crf35'):
                d2, E2, t2 = dfs[cond], Es[cond], p3_sets[cond]
                (s2,), _ = _apply(m, df, E, tr, d2, E2, t2)
                rr[cond.upper().replace('CRF', 'CRF ')] = ex.auc(d2.loc[t2, 'label'].to_numpy(), s2)
            p3.append(rr)
            print('P2', {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    t, sh, p3 = pd.DataFrame(rows), pd.DataFrame(sh), pd.DataFrame(p3)
    t.to_csv(TAB / 'c_p2_camera.csv', index=False)
    sh.to_csv(TAB / 'c_p3_shared_fpr.csv', index=False)
    p3.to_csv(TAB / 'c_p3_reencode.csv', index=False)
    # significance: SNC(+cam) vs the best baseline under the same training data
    tests = []
    for suf in ('', '+cam'):
        base = max([k + suf for k in EMB_KINDS], key=lambda k: t.set_index('Method').loc[k, 'AUC'])
        for prop in ('SNC' + suf, 'CLIP+SNC' + suf):
            d, z, p = ex.delong(y, scores[base][0], scores[prop][0])
            tests.append({'Comparison': f'{prop} vs {base}', 'dAUC': d, 'p_DeLong': p})
        d, z, p = ex.delong(y, scores['SNC' + suf][0], scores['D3+SNC' + suf][0])
        tests.append({'Comparison': f'D3+SNC{suf} vs SNC{suf}', 'dAUC': d, 'p_DeLong': p})
    d, z, p = ex.delong(y, scores['D3'][0], scores['SNC'][0])
    tests.insert(0, {'Comparison': 'SNC vs D3', 'dAUC': d, 'p_DeLong': p})
    tt = pd.DataFrame(tests)
    tt.to_csv(TAB / 'c_p2_tests.csv', index=False)
    np.savez(RES / 'c_p2_scores.npz', y=y, **{k.replace('+', '_'): v[0] for k, v in scores.items()})
    return t, tt, sh, p3


def _apply(m, df, E, tr, d2, E2, t2):
    """Fit on the CRF 23 training rows, score the re-encoded test rows of another condition."""
    if m.name == 'D3':
        return [d2.loc[t2, 'd3'].to_numpy()], None
    y = df.loc[tr, 'label'].to_numpy()
    if m.stack:
        Xe = E[m.stack][tr]
        oof = cross_val_predict(hd_model(), Xe, y, cv=CV5, method='decision_function')
        me = hd_model().fit(Xe, y)
        ml = lo_model().fit(np.c_[df.loc[tr, m.feats].to_numpy(float), oof], y)
        return [ml.decision_function(np.c_[d2.loc[t2, m.feats].to_numpy(float),
                                           me.decision_function(E2[m.stack][t2])])], None
    mk = hd_model if m.emb else lo_model
    mm = mk().fit(m.X(df, E, tr), y)
    return [mm.decision_function(m.X(d2, E2, t2))], None


# ------------------------------------------------------------------ motion strata for the baselines
def strata(df, E):
    tw, _, te = p2_rows(df)
    y = df.loc[te, 'label'].to_numpy()
    sc = {}
    for m in METHODS:
        if m.name in ('D3', 'SNC', 'CLIP-LP', 'DINOv2-LP', 'X-CLIP-LP'):
            (s,), _ = m.fit_predict(df, E, tw, [te])
            sc[m.name] = s
    sc['SNC w/o motion'] = Method('x', feats=[f for f in NOISE if f != 'pix_motion']).fit_predict(
        df, E, tw, [te])[0][0]
    q = pd.qcut(df.loc[te, 'pix_motion'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4']).to_numpy()
    rows = []
    for qq in ['Q1', 'Q2', 'Q3', 'Q4']:
        k = q == qq
        rows.append({'Quartile': qq, 'n real/fake': f'{(y[k] == 0).sum()}/{(y[k] == 1).sum()}',
                     **{n: ex.auc(y[k], s[k]) for n, s in sc.items()}})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'c_motion_strata.csv', index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', type=Path, required=True)
    a = ap.parse_args()
    ex.CLIPS = a.clips
    dfs, Es, miss = {}, {}, {}
    for c in ('crf23', 'crf28', 'crf35'):
        dfs[c], Es[c], miss[c] = load(c)
    print('rows', {c: len(d) for c, d in dfs.items()}, 'missing embeddings', miss, flush=True)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    t1 = p1(dfs['crf23'], Es['crf23'])
    print(t1.round(1).to_string())
    t2, tt, sh, p3 = p2_p3(dfs, Es)
    for x in (t2, tt, sh, p3):
        print(x.round(2).to_string())
    st = strata(dfs['crf23'], Es['crf23'])
    print(st.round(1).to_string())
    json.dump({'rows': {c: len(d) for c, d in dfs.items()}, 'missing': miss},
              open(RES / 'c_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
