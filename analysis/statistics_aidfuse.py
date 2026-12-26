"""Statistical analyses of the AidFuse paper, computed from the stored predictions.

Input : RUNS/<exp>/<aug>/<model>/<split>/s<seed>/video_probs.npz  (videos, y, probs, group, owner), as written by the notebooks,
        and optionally a CSV with the pose quality per video (columns video, no_pose, leg_conf) for the GEE model.
Output: CSV files in --out.

    python statistics_aidfuse.py --runs /path/to/maa/runs --pose pose_quality_video.csv --out results

  primary.csv         12 primary comparisons with A4: paired bootstrap over videos, Holm-Bonferroni, hierarchical bootstrap over
                      participants/videos/seeds, sign test over the aid users under CG (Table 4, Tables S4, S16, S24, S28 and S32)
  secondary_bh.csv    other methods against A4, Benjamini-Hochberg (Table 3, Table S29; the paper corrects a larger family of tests)
  noninferiority.csv  subjects without aids, 90% CI, margins 1, 2 and 5 points (Tables S6, S16 and S27)
  control_JB.csv      AidFuse-JB against four box-frame networks of equal cost (Table S22)
  regret.csv          regret over 21 settings (Table S12; learned weights and stacking are computed in aidfuse/maa_rev.py)
  levels.csv          video macro-F1 of every configuration, mean and SD over seeds (Tables 3 and 5, Tables S3 and S9; learned
                      weights, stacking and the single-network variants are computed in aidfuse/maa_rev.py)
  average_difference.csv  difference averaged over the 21 settings, with shared videos resampled together (Section 5.8, Table S12)
  error_overlap.csv   disagreement and correlation of correctness between the two networks of a pair (Table S25)
  gee.csv             logistic GEE clustered by participant, bias-reduced errors, t with 14 d.f. (Table S13)

Without SAFER predictions (runs/S9/...), all analyses are restricted to CARR.

Bootstrap limits vary slightly with the random seed and the number of resamples (--B, --B2).
"""
import argparse
import os

import numpy as np
import pandas as pd

PROT = {'CS': ['CS1', 'CS2', 'CS3', 'CS4'], 'CL': ['CL1', 'CL2', 'CL3', 'CL4'], 'CG': ['CG'], 'SZ': ['SZ']}
MODELS = ['ST-GCN', 'ST-GCN++', 'CTR-GCN']
# configuration: (streams on CARR, streams on SAFER); '#1' = the next training seed
CONFIG = {
    'A0': ('S1@A0', 'S9@A0'), 'A4': ('S3@A4', 'S9@A4'), 'Body': ('S3b@A4+U5', 'S9@A4+U5'),
    'OCC': ('S4@A4+OCC', 'S9@A4+OCC'), 'ASM': ('S4@A4+ASM', 'S9@A4+ASM'), 'MIX': ('S4@A4+MIX', 'S9@A4+MIX'),
    'AidFuse-J': ('S3@A4|S3b@A4+U5', 'S9@A4|S9@A4+U5'),
    'AidFuse-JB': ('S3@A4|R1@A4+BONE|S3b@A4+U5|R1@A4+U5+BONE', 'S9@A4|S9@A4+BONE|S9@A4+U5|S9@A4+U5+BONE'),
    'Box+box': ('S3@A4|S3@A4#1', 'S9@A4|S9@A4#1'),
    'Body+body': ('S3b@A4+U5|S3b@A4+U5#1', 'S9@A4+U5|S9@A4+U5#1'),
    'Joint+bone box (2)': ('S3@A4|R1@A4+BONE', 'S9@A4|S9@A4+BONE'),
    'Joint+bone body (2)': ('S3b@A4+U5|R1@A4+U5+BONE', 'S9@A4+U5|S9@A4+U5+BONE'),
    'Joint+bone box (4)': ('S3@A4|R1@A4+BONE|S3@A4#1|R1@A4+BONE#1', 'S9@A4|S9@A4+BONE|S9@A4#1|S9@A4+BONE#1'),
}
CELLS = [('CS', 'all'), ('CL', 'all'), ('CG', 'all'), ('SZ', 'dis'), ('SZ', 'nondis')]   # dis = aid users / wheelchair


class Runs:
    def __init__(self, root):
        self.root, self.cache = root, {}

    def unit(self, exp, aug, model, split, seed):
        k = (exp, aug, model, split, seed)
        if k not in self.cache:
            z = np.load(f'{self.root}/{exp}/{aug}/{model}/{split}/s{seed}/video_probs.npz', allow_pickle=True)
            self.cache[k] = {n: z[f] for n, f in (('v', 'videos'), ('y', 'y'), ('p', 'probs'), ('g', 'group'), ('o', 'owner'))}
        return self.cache[k]

    def stream(self, spec, model, prot, seed, n_seeds):
        exp, aug = spec.split('@')
        if '#' in aug:
            aug, k = aug.split('#')
            seed = (seed + int(k)) % n_seeds
        us = [self.unit(exp, aug, model, sp, seed) for sp in PROT[prot]]       # pool the folds
        r = {k: np.concatenate([u[k] for u in us]) for k in us[0]}
        o = np.argsort(r['v'].astype(str))
        return {k: v[o] for k, v in r.items()}

    def get(self, config, model, prot, sub):
        """Labels Y and predictions P (seeds x videos) and the participant of each video."""
        S = 3 if prot == 'SZ' else 5
        out = []
        for s in range(S):
            parts = [self.stream(x, model, prot, s, S) for x in CONFIG[config][prot == 'SZ'].split('|')]
            r = dict(parts[0])
            r['p'] = np.mean([q['p'].astype(float) for q in parts], 0)
            out.append(r)
        m = np.ones(len(out[0]['y']), bool) if sub == 'all' else out[0]['g'].astype(str) == sub
        return dict(Y=np.stack([r['y'][m] for r in out]).astype(int), P=np.stack([r['p'][m].argmax(1) for r in out]),
                    o=out[0]['o'][m].astype(str), v=out[0]['v'][m].astype(str), K=7 if prot == 'SZ' else 6)


def macro_f1(y, p, K):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    d = cm.sum(0) + cm.sum(1)
    return 100 * (2 * tp[d > 0] / d[d > 0]).mean()


def f1(a):
    return float(np.mean([macro_f1(y, p, a['K']) for y, p in zip(a['Y'], a['P'])]))


def bootstrap(a, b, B, rng, hierarchical=False, level=95):
    """Difference b - a (mean over seeds) with a percentile interval and a two-sided p-value."""
    S, n = a['Y'].shape
    assert (a['v'] == b['v']).all()
    own = np.unique(a['o'])
    ix = {o: np.where(a['o'] == o)[0] for o in own}
    d = np.empty(B)
    for t in range(B):
        if hierarchical:
            i = np.concatenate([rng.choice(ix[o], len(ix[o])) for o in rng.choice(own, len(own))])
            ss = rng.integers(0, S, S)
        else:
            i, ss = rng.integers(0, n, n), range(S)
        d[t] = np.mean([macro_f1(b['Y'][s, i], b['P'][s, i], b['K']) - macro_f1(a['Y'][s, i], a['P'][s, i], a['K']) for s in ss])
    lo, hi = np.percentile(d, [(100 - level) / 2, (100 + level) / 2])
    p = min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
    return f1(b) - f1(a), lo, hi, p


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    r = np.empty(len(p))
    r[o] = np.minimum(q, 1)
    return r


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    r = np.empty(len(p))
    r[o] = np.minimum(q, 1)
    return r


def sign_test(a, b):
    from scipy.stats import binomtest
    d = [((b['Y'] == b['P'])[:, a['o'] == o].mean() - (a['Y'] == a['P'])[:, a['o'] == o].mean()) for o in np.unique(a['o'])]
    up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return f'{up}/{down}', binomtest(up, up + down).pvalue


def primary(R, B, rng):
    out = []
    for cfg in ('AidFuse-J', 'AidFuse-JB', 'Joint+bone box (2)', 'Joint+bone body (2)', 'Box+box', 'Body+body', 'Joint+bone box (4)'):
        rows = []
        for prot, sub in [c for c in CELLS if c != ('SZ', 'nondis')]:
            for m in MODELS:
                a, b = R.get('A4', m, prot, sub), R.get(cfg, m, prot, sub)
                d, lo, hi, p = bootstrap(a, b, B, rng)
                _, hl, hh, _ = bootstrap(a, b, B, rng, hierarchical=True)
                s = sign_test(a, b) if prot == 'CG' else ('', np.nan)
                rows.append(dict(config=cfg, protocol=prot, model=m, f1=f1(b), diff=d, lo=lo, hi=hi, p=p, hier_lo=hl, hier_hi=hh,
                                 sign=s[0], sign_p=s[1]))
        T = pd.DataFrame(rows)
        T['p_holm'] = holm(T.p)
        c = T.protocol != 'SZ'
        T.loc[c, 'p_holm_carr'] = holm(T.p[c])               # nine CARR tests only (Table S28)
        out.append(T)
    return pd.concat(out)


def secondary(R, B, rng):
    rows = []
    for prot, sub in SETTINGS:
        for m in MODELS:
            a = R.get('A4', m, prot, sub)
            for cfg in ('OCC', 'ASM', 'MIX', 'Body', 'Box+box', 'Body+body'):
                d, lo, hi, p = bootstrap(a, R.get(cfg, m, prot, sub), B, rng)
                rows.append(dict(config=cfg, protocol=prot, subset=sub, model=m, diff=d, lo=lo, hi=hi, p=p))
    T = pd.DataFrame(rows)
    T['q_bh'] = benjamini_hochberg(T.p)
    return T


def noninferiority(R, B, rng):
    rows = []
    for cfg in ('AidFuse-J', 'AidFuse-JB'):
        for prot in [p for p in ('CS', 'CL', 'SZ') if (p, 'nondis') in SETTINGS or p != 'SZ']:
            for m in MODELS:
                a, b = R.get('A4', m, prot, 'nondis'), R.get(cfg, m, prot, 'nondis')
                d, lo, hi, _ = bootstrap(a, b, B, rng, level=90)
                _, hl, hh, _ = bootstrap(a, b, B, rng, hierarchical=True, level=90)
                rows.append(dict(config=cfg, protocol=prot, model=m, diff=d, ci90_lo=lo, ci90_hi=hi, hier90_lo=hl, hier90_hi=hh,
                                 **{f'noninferior_{k}': lo > -k for k in (1, 2, 5)}))
    return pd.DataFrame(rows)


def control(R, B, rng):
    rows = []
    for prot, sub in CELLS:
        for m in MODELS:
            a, b = R.get('Joint+bone box (4)', m, prot, sub), R.get('AidFuse-JB', m, prot, sub)
            d, lo, hi, p = bootstrap(a, b, B, rng)
            rows.append(dict(protocol=prot, subset=sub, model=m, control=f1(a), JB=f1(b), diff=d, lo=lo, hi=hi, p=p))
    T = pd.DataFrame(rows)
    T['q_bh'] = benjamini_hochberg(T.p)
    return T


def regret(R):
    cfgs = [c for c in CONFIG if c not in ('A0', 'OCC', 'ASM', 'MIX')]
    rows = [dict(cell=f'{pr}-{sub}', model=m, config=c, f1=f1(R.get(c, m, pr, sub)))
            for pr, sub in SETTINGS
            for m in MODELS for c in cfgs]
    T = pd.DataFrame(rows)
    T['regret'] = T.groupby(['cell', 'model']).f1.transform('max') - T.f1
    return T.groupby('config').regret.agg(settings='size', mean='mean', max='max', wins=lambda r: int((r < 1e-9).sum())).sort_values('mean')


SETTINGS = [('CS', 'all'), ('CS', 'dis'), ('CL', 'all'), ('CL', 'dis'), ('CG', 'all'), ('SZ', 'dis'), ('SZ', 'nondis')]


def levels(R):
    rows = []
    for pr, sub in SETTINGS:
        for m in MODELS:
            for c in CONFIG:
                a = R.get(c, m, pr, sub)
                v = [macro_f1(y, p, a['K']) for y, p in zip(a['Y'], a['P'])]
                rows.append(dict(protocol=pr, subset=sub, model=m, config=c, seeds=len(v), f1=np.mean(v), sd=np.std(v, ddof=1)))
    return pd.DataFrame(rows)


def error_overlap(R):
    pairs = {n: CONFIG[c] for n, c in (('box+body', 'AidFuse-J'), ('box+box', 'Box+box'), ('body+body', 'Body+body'),
                                       ('joint+bone (box)', 'Joint+bone box (2)'))}
    rows = []
    for name, spec in pairs.items():
        for pr, sub in SETTINGS:
            for m in MODELS:
                S, v = (3 if pr == 'SZ' else 5), []
                for s in range(S):
                    a, b = (R.stream(x, m, pr, s, S) for x in spec[pr == 'SZ'].split('|'))
                    k = np.ones(len(a['y']), bool) if sub == 'all' else a['g'].astype(str) == sub
                    pa, pb, y = a['p'].argmax(1)[k], b['p'].argmax(1)[k], a['y'][k]
                    v.append((100 * (pa != pb).mean(), np.corrcoef(pa == y, pb == y)[0, 1]))
                rows.append(dict(pair=name, protocol=pr, subset=sub, model=m, disagreement=np.mean([x[0] for x in v]), phi=np.mean([x[1] for x in v])))
    return pd.DataFrame(rows)


def weighted_f1(y, p, w, K):
    cm = np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    d = cm.sum(0) + cm.sum(1)
    return 100 * (2 * tp[d > 0] / d[d > 0]).mean()


def average_difference(R, c1, c2, B, rng, hierarchical=False):
    """c2 - c1 averaged over all settings. A CARR video keeps the same weight in every protocol of a resample."""
    A = {(p, s, m): (R.get(c1, m, p, s), R.get(c2, m, p, s)) for p, s in SETTINGS for m in MODELS}
    pools = {}
    for D in sorted({'SZ' if k[0] == 'SZ' else 'CARR' for k in A}):
        own = {}
        for k, (a, _) in A.items():
            if (k[0] == 'SZ') == (D == 'SZ'):
                own.update(zip(a['v'], a['o']))
        v = np.array(sorted(own))
        pools[D] = v, np.array([own[x] for x in v])
    pool = {k: 'SZ' if k[0] == 'SZ' else 'CARR' for k in A}
    ix = {k: np.searchsorted(pools[pool[k]][0], a['v']) for k, (a, _) in A.items()}
    sub = np.array([k[0] != 'SZ' and k[1] == 'dis' for k in A])                    # subsets of CS and CL
    point = np.array([f1(b) - f1(a) for a, b in A.values()])
    out = np.empty((B, 2))
    for t in range(B):
        w = {}
        for D, (v, o) in pools.items():
            if hierarchical:
                w[D] = np.zeros(len(v))
                for x in rng.choice(np.unique(o), len(np.unique(o))):
                    i = np.where(o == x)[0]
                    np.add.at(w[D], rng.choice(i, len(i)), 1)
            else:
                w[D] = np.bincount(rng.integers(0, len(v), len(v)), minlength=len(v)).astype(float)
        d = []
        for k, (a, b) in A.items():
            q = w[pool[k]][ix[k]]
            d.append(np.nan if q.sum() == 0 else np.mean([weighted_f1(b['Y'][s], b['P'][s], q, b['K'])
                                                          - weighted_f1(a['Y'][s], a['P'][s], q, a['K']) for s in range(len(a['Y']))]))
        d = np.array(d)
        out[t] = np.nanmean(d), np.nanmean(d[~sub])
    lo, hi = np.nanpercentile(out, [2.5, 97.5], axis=0)
    return [dict(control=c1, config=c2, resampled='participants' if hierarchical else 'videos', settings=n, diff=x, lo=l, hi=h)
            for n, x, l, h in zip((len(point), int((~sub).sum())), (point.mean(), point[~sub].mean()), lo, hi)]


def gee(R, pose_csv):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy import stats
    aid = ['P07', 'P08', 'P09', 'P10', 'P11', 'P12', 'P13']
    rows = []
    for m in MODELS:
        for c in ('A4', 'Body', 'AidFuse-J'):
            g = R.get(c, m, 'CL', 'all')
            for s in range(len(g['Y'])):
                rows.append(pd.DataFrame(dict(model=m, variant=c, video=g['v'], owner=g['o'], correct=(g['Y'][s] == g['P'][s]).astype(int))))
    D = pd.concat(rows, ignore_index=True).join(pd.read_csv(pose_csv).set_index('video'), on='video')
    D['aid'], D['np10'], D['leg10'] = D.owner.isin(aid).astype(int), D.no_pose * 10, D.leg_conf * 10
    r = smf.gee('correct ~ C(variant, Treatment("A4")) * (np10 + aid) + leg10 + C(model)', groups='owner', data=D,
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit(cov_type='bias_reduced')
    df = D.owner.nunique() - 1
    t = stats.t.ppf(0.975, df)
    return pd.DataFrame(dict(OR=np.exp(r.params), lo=np.exp(r.params - t * r.bse), hi=np.exp(r.params + t * r.bse),
                             p=2 * stats.t.sf(np.abs(r.params / r.bse), df)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--pose')
    ap.add_argument('--out', default='results')
    ap.add_argument('--B', type=int, default=5000, help='bootstrap resamples of the primary tests')
    ap.add_argument('--B2', type=int, default=2000, help='bootstrap resamples of the other tests')
    ap.add_argument('--seed', type=int, default=0)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    if not os.path.isdir(f'{A.runs}/S9'):
        print('no SAFER predictions found: CARR only; Holm over 9 instead of 12 tests, averages over 15 instead of 21 settings')
        CELLS[:] = [c for c in CELLS if c[0] != 'SZ']
        SETTINGS[:] = [c for c in SETTINGS if c[0] != 'SZ']
    R, rng = Runs(A.runs), np.random.default_rng(A.seed)
    B2 = A.B2
    primary(R, A.B, rng).round(4).to_csv(f'{A.out}/primary.csv', index=False)
    secondary(R, B2, rng).round(4).to_csv(f'{A.out}/secondary_bh.csv', index=False)
    noninferiority(R, B2, rng).round(4).to_csv(f'{A.out}/noninferiority.csv', index=False)
    control(R, B2, rng).round(4).to_csv(f'{A.out}/control_JB.csv', index=False)
    regret(R).round(3).to_csv(f'{A.out}/regret.csv')
    error_overlap(R).round(3).to_csv(f'{A.out}/error_overlap.csv', index=False)
    levels(R).round(2).to_csv(f'{A.out}/levels.csv', index=False)
    pd.DataFrame(sum([average_difference(R, a, b, B2, rng, h) for a, b in (('Joint+bone box (4)', 'AidFuse-JB'), ('AidFuse-J', 'Body+body'))
                      for h in (False, True)], [])).round(3).to_csv(f'{A.out}/average_difference.csv', index=False)
    if A.pose:
        gee(R, A.pose).round(4).to_csv(f'{A.out}/gee.csv')
    print('written to', A.out)
