"""AP / AUC for D3 score files, following official eval.py.

Official protocol: for each fake subset, the first max_len=1000 rows of the real CSV and of the
fake CSV are scored and AP = average_precision_score(1 - y_true, score), i.e. the *real* class is
the positive class (a high 2nd-order std means real). AUC is symmetric, so it is the same either way.
Here the "first 1000 rows" are a fixed random sample (seeded) because the official CSV row order
depends on os.walk order, which is not defined.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

FAKES = ['Crafter', 'Gen2', 'HotShot', 'Lavie', 'ModelScope', 'MoonValley', 'MorphStudio',
         'Show_1', 'Sora', 'WildScrape']
PAPER_NAMES = {'Crafter': 'Crafter', 'Gen2': 'Gen2', 'HotShot': 'HotShot', 'Lavie': 'Lavie',
               'ModelScope': 'MSE', 'MoonValley': 'MV', 'MorphStudio': 'MSO', 'Show_1': 'Show-1',
               'Sora': 'Sora', 'WildScrape': 'WS'}


def sample(df, n, seed):
    return df if len(df) <= n else df.sample(n=n, random_state=seed)


def pair_metrics(real, fake, col):
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    s = np.r_[real[col].values, fake[col].values]
    return 100 * average_precision_score(1 - y, s), 100 * roc_auc_score(1 - y, s)


def subset_table(df, col='score2_l2', max_len=1000, seed=0, real_name='real_MSRVTT', fakes=FAKES):
    real = sample(df[df.subset == real_name], max_len, seed)
    out = {}
    for f in fakes:
        fake = df[df.subset == f]
        if len(fake) == 0:
            continue
        out[f] = pair_metrics(real, sample(fake, max_len, seed), col)
    t = pd.DataFrame(out, index=['AP', 'AUC']).T
    t.loc['mean'] = t.mean()
    return t


def bootstrap_map(df, col='score2_l2', max_len=1000, n_boot=1000, seed=0, real_name='real_MSRVTT', fakes=FAKES):
    """95 % CI of mAP / mean AUC: resample real and fake videos with replacement (per subset)."""
    rng = np.random.default_rng(seed)
    real = sample(df[df.subset == real_name], max_len, seed)
    fakes = [sample(df[df.subset == f], max_len, seed) for f in fakes if (df.subset == f).any()]
    aps, aucs = [], []
    for _ in range(n_boot):
        r = real.iloc[rng.integers(0, len(real), len(real))]
        vals = [pair_metrics(r, f.iloc[rng.integers(0, len(f), len(f))], col) for f in fakes]
        aps.append(np.mean([v[0] for v in vals])); aucs.append(np.mean([v[1] for v in vals]))
    return np.percentile(aps, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5])
