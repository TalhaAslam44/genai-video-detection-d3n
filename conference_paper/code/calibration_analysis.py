"""Calibration under real-domain shift (conference paper, Sec. V-C/V-F).

All detectors are trained on web reals + GenBuster fakes (P2 'web' training). For each one we report
  * nominal vs. realised FPR on camera-original test reals for nominal targets 1..20 % (threshold = percentile of
    out-of-fold training-real scores, fixed before testing)                         -> c_calibration_curve.csv
  * FPR per capture group at the nominal 5 % threshold                              -> c_fpr_groups.csv
  * recalibration: same trained model, threshold re-set at 5 % FPR on camera-original reals of the VISION
    *training* devices (no retraining; test phones stay unseen)                     -> c_recalibration.csv
Run (thesis venv, from genai_a2_d3/): python conference_paper/code/calibration_analysis.py --clips <a3_clips>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conference_experiments as ce  # noqa: E402
import experiments as ex  # noqa: E402

TARGETS = [1, 2, 5, 10, 15, 20]
SHOW = ['D3', 'CLIP-LP', 'CLIP-Delta', 'DINOv2-LP', 'X-CLIP-LP', 'SNC', 'D3+SNC', 'CLIP+SNC']


def oof_and_test(m, df, E, tr, tests):
    """Out-of-fold training scores and test scores of one method (web training)."""
    y = df.loc[tr, 'label'].to_numpy()
    if m.name == 'D3':
        return df.loc[tr, 'd3'].to_numpy(), [df.loc[t, 'd3'].to_numpy() for t in tests]
    if m.stack:
        Xe = E[m.stack][tr]
        oofe = cross_val_predict(ce.hd_model(), Xe, y, cv=ce.CV5, method='decision_function')
        me = ce.hd_model().fit(Xe, y)
        Xtr = np.c_[df.loc[tr, m.feats].to_numpy(float), oofe]
        Xte = [np.c_[df.loc[t, m.feats].to_numpy(float), me.decision_function(E[m.stack][t])] for t in tests]
        mk = ce.lo_model
    else:
        Xtr, Xte = m.X(df, E, tr), [m.X(df, E, t) for t in tests]
        mk = ce.hd_model if m.emb else ce.lo_model
    oof = cross_val_predict(mk(), Xtr, y, cv=ce.CV5, method='decision_function')
    mm = mk().fit(Xtr, y)
    return oof, [mm.decision_function(x) for x in Xte]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', type=Path, required=True)
    a = ap.parse_args()
    ex.CLIPS = a.clips
    df, E, _ = ce.load('crf23')
    tw, _, te = ce.p2_rows(df)
    ytr, y = df.loc[tw, 'label'].to_numpy(), df.loc[te, 'label'].to_numpy()
    cam_cal = df[(df.subset == 'vision') & (df.vision_split == 'train')].index.to_numpy()   # reals, train phones
    gb_te_real = df[(df.subset == 'gb_real') & (df.split == 'test')].index.to_numpy()        # in-domain web reals
    tsub = df.loc[te]
    groups = {'VISION still': (tsub.subset == 'vision') & (tsub.scene == 'still'),
              'VISION move': (tsub.subset == 'vision') & (tsub.scene == 'move'),
              'VISION pan/rot': (tsub.subset == 'vision') & (tsub.scene == 'panrot'),
              'FloreView flat': (tsub.subset == 'floreview') & tsub.scene.str.startswith('Flat'),
              'FloreView natural': (tsub.subset == 'floreview') & tsub.scene.str.startswith('Nat'),
              'FloreView H.264': (tsub.subset == 'floreview') & tsub.scene.str.contains('h264'),
              'FloreView HEVC': (tsub.subset == 'floreview') & tsub.scene.str.contains('h265')}
    curve, grp, rec = [], [], []
    for m in [mm for mm in ce.METHODS if mm.name in SHOW]:
        oof, (s, s_cal, s_web) = oof_and_test(m, df, E, tw, [te, cam_cal, gb_te_real])
        r_tr = oof[ytr == 0]
        for t in TARGETS:
            thr = np.percentile(r_tr, 100 - t)
            curve.append({'Method': m.name, 'target': t, 'FPR camera': 100 * (s[y == 0] > thr).mean(),
                          'FPR web (in-domain)': 100 * (s_web > thr).mean(),
                          'TPR': 100 * (s[y == 1] > thr).mean()})
        thr5 = np.percentile(r_tr, 95)
        pred = s > thr5
        grp.append({'Method': m.name, **{g: 100 * pred[k.to_numpy()].mean() for g, k in groups.items()},
                    'n': {g: int(k.sum()) for g, k in groups.items()}})
        thr_c = np.percentile(s_cal, 95)                             # recalibrated on camera reals (train phones)
        rec.append({'Method': m.name, 'AUC': ex.auc(y, s),
                    'TPR (web thr)': 100 * (s[y == 1] > thr5).mean(), 'FPR (web thr)': 100 * (s[y == 0] > thr5).mean(),
                    'TPR (cam thr)': 100 * (s[y == 1] > thr_c).mean(), 'FPR (cam thr)': 100 * (s[y == 0] > thr_c).mean(),
                    'n cal reals': len(cam_cal)})
        print(rec[-1], flush=True)
    out = ce.TAB
    pd.DataFrame(curve).to_csv(out / 'c_calibration_curve.csv', index=False)
    g = pd.DataFrame(grp)
    g.drop(columns='n').to_csv(out / 'c_fpr_groups.csv', index=False)
    pd.Series(grp[0]['n']).to_csv(out / 'c_fpr_groups_n.csv')
    pd.DataFrame(rec).to_csv(out / 'c_recalibration.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(pd.DataFrame(curve).pivot(index='Method', columns='target', values='FPR camera').round(1).to_string())
    print(g.drop(columns='n').round(1).to_string())
    print(pd.DataFrame(rec).round(1).to_string())


if __name__ == '__main__':
    main()
