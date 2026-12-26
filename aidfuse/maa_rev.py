"""
MAA revision (CMC round 1): validation probabilities, extra fusion rules and the comparison tables they need.

Fusion specs (late fusion of saved video probabilities; streams 'exp@aug', same backbone, same fold and seed):
  FUSE:a|b        equal-weight mean (AidFuse = FUSE:S3@A4|S3b@A4+U5)
  W30:a|b         weighted mean, weight 0.30 on the LAST stream (W50 = FUSE for two streams)
  QFUSE:a|b       pose-quality weight on the last stream, w = 0.5 (1 + m), m = fraction of frames without joints
  CFUSE:a|b       confidence-aware: each stream weighted by its own max class probability, per video
  LFUSE:a|b       learned weight: w on the last stream chosen on the validation videos of the same fold and seed
                  (grid 0, 0.05, ..., 1; ties -> closest to 0.5), then applied to the test videos
  STACK:a|b       stacking: multinomial logistic regression on the concatenated log-probabilities of the
                  validation videos of the same fold and seed
Single streams are written 'exp@aug'. A model other than the row's backbone: 'exp@aug@model'.
"""
import os, glob, json, time, importlib
import numpy as np

import maa
from maa import C

KINDS = ('FUSE', 'QFUSE', 'CFUSE', 'LFUSE', 'STACK')


# ============================================================================ validation probabilities
def _video_probs(model, ds, F_or_meta, cfg, n_cls):
    import torch
    from torch.utils.data import DataLoader
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    dev = next(model.parameters()).device.type
    dl = DataLoader(ds, batch_size=cfg['batch'], shuffle=False, num_workers=cfg['workers'], pin_memory=dev == 'cuda')
    _, _, probs, idx = C.predict(model, dl, dev, dev == 'cuda')
    wv = np.array([ds.items[i][0] for i in idx])
    vids = sorted(set(wv))
    vp = np.stack([probs[wv == v].mean(0) for v in vids]) if vids else np.zeros((0, n_cls))
    meta = F_or_meta['videos']
    return dict(videos=np.array(vids), probs=vp, y=np.array([meta[v]['cls'] for v in vids]),
                group=np.array([meta[v]['group'] for v in vids]), owner=np.array([meta[v]['owner'] for v in vids]))


def _claim(rdir, name='VAL'):
    lock = f'{rdir}/{name}.lock'
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 1800:
        try:
            if json.load(open(lock)).get('session') != C.SESSION:
                return False
        except Exception:
            return False
    C.save_json({'session': C.SESSION}, lock)
    return True


def val_probs_carr(P, F, seq, u):
    """val_probs.npz for a finished CARR unit (from best.pt), needed by LFUSE and STACK."""
    import torch
    rdir = maa.unit_dir(P, u)
    out = f'{rdir}/val_probs.npz'
    if os.path.exists(out) or not os.path.exists(f'{rdir}/best.pt') or not _claim(rdir):
        return False
    m = u['model']
    cfg = dict(batch=maa.CFG['BATCH'][m], workers=maa.CFG['WORKERS'])
    net = maa.build(m)
    net.load_state_dict(torch.load(f'{rdir}/best.pt', map_location='cpu', weights_only=False)['model'])
    va = maa.make_windows(C.load_split(P, u['split'])['val'], seq)
    np.savez_compressed(out, **_video_probs(net, maa.SkelDS(va, seq, F, False, u['aug']), F, cfg, 6))
    try:
        os.remove(f'{rdir}/VAL.lock')
    except OSError:
        pass
    return True


def val_probs_safer(P, seq, F, prots, K, u):
    import torch
    import maa_safer as S
    rdir = S.unit_dir(P, u)
    out = f'{rdir}/val_probs.npz'
    if os.path.exists(out) or not os.path.exists(f'{rdir}/best.pt') or not _claim(rdir):
        return False
    m = u['model']
    cfg = dict(batch=maa.CFG['BATCH'][m], workers=maa.CFG['WORKERS'])
    net = S.build_k(m, K)
    net.load_state_dict(torch.load(f'{rdir}/best.pt', map_location='cpu', weights_only=False)['model'])
    va = S.windows(prots[u['split']]['val'], seq, S.EVAL_WIN_PER_SEG)
    np.savez_compressed(out, **_video_probs(net, maa.SkelDS(va, seq, F, False, u['aug']), F, cfg, K))
    try:
        os.remove(f'{rdir}/VAL.lock')
    except OSError:
        pass
    return True


def fill_val_probs(fn, units, *args):
    n = 0
    for u in units:
        try:
            n += bool(fn(*args, u))
        except Exception as e:                      # a missing checkpoint must not stop a session
            C.log(f'val probs {u}: {e}')
    C.log(f'validation probabilities written for {n} units')
    return n


# ============================================================================ probabilities of a spec
def _load(f):
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    return {str(v): (int(y), np.asarray(p, np.float64), str(g)) for v, y, p, g in
            zip(z['videos'], z['y'], z['probs'], z['group'])}


def _stream(root, s, model, split, seed, which):
    e, a, *mm = s.split('@')
    if '#' in a:                                    # ensemble control: same variant, next seed
        a, k = a.split('#')
        seed = (seed + int(k)) % 5
    return _load(f"{root}/{e}/{a}/{mm[0] if mm else model}/{split}/s{seed}/{which}.npz")


def _f1(y, p, k):
    return maa._f1(np.asarray(y), np.asarray(p), k)


def _learn_w(V, k):
    """Weight on the last of two streams that maximises validation macro-F1."""
    keys = sorted(V[0])
    y = [V[0][v][0] for v in keys]
    best, bw = -1, 0.5
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        f = _f1(y, [int(np.argmax((1 - w) * V[0][v][1] + w * V[1][v][1])) for v in keys], k)
        if f > best + 1e-12 or (abs(f - best) <= 1e-12 and abs(w - 0.5) < abs(bw - 0.5)):
            best, bw = f, w
    return bw


def _stack(V, T, k):
    from sklearn.linear_model import LogisticRegression
    keys = sorted(V[0])
    X = np.hstack([np.log(np.clip(np.stack([s[v][1] for v in keys]), 1e-6, 1)) for s in V])
    y = np.array([V[0][v][0] for v in keys])
    if len(set(y)) < 2:
        return None
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(X, y)
    tk = sorted(T[0])
    Xt = np.hstack([np.log(np.clip(np.stack([s[v][1] for v in tk]), 1e-6, 1)) for s in T])
    pt = np.zeros((len(tk), k))
    pt[:, clf.classes_] = clf.predict_proba(Xt)
    return {v: pt[i] for i, v in enumerate(tk)}


def spec_probs(root, spec, model, split, seed, k=6, qual=None):
    """{video: (y, probs, group)} for one fold and seed. root = <WORK>/maa/runs."""
    if ':' not in spec:
        return _stream(root, spec, model, split, seed, 'video_probs')
    kind, rest = spec.split(':', 1)
    parts = rest.split('|')
    T = [_stream(root, s, model, split, seed, 'video_probs') for s in parts]
    if any(t is None for t in T):
        return None
    keys = list(T[0])
    if kind == 'FUSE':
        return {v: (T[0][v][0], np.mean([t[v][1] for t in T], 0), T[0][v][2]) for v in keys}
    if kind.startswith('W') and kind[1:].isdigit():
        w = int(kind[1:]) / 100
        return {v: (T[0][v][0], (1 - w) * T[0][v][1] + w * T[1][v][1], T[0][v][2]) for v in keys}
    if kind == 'QFUSE':
        q = maa.QUAL if qual is None else qual
        if not q:
            raise RuntimeError('QFUSE needs maa.video_quality(seq) first')
        return {v: (T[0][v][0], (1 - (w := 0.5 * (1 + q.get(v, 0.0)))) * T[0][v][1] + w * T[1][v][1], T[0][v][2])
                for v in keys}
    if kind == 'CFUSE':
        out = {}
        for v in keys:
            c = np.array([t[v][1].max() for t in T])
            out[v] = (T[0][v][0], np.sum([ci * t[v][1] for ci, t in zip(c / c.sum(), T)], 0), T[0][v][2])
        return out
    if kind in ('LFUSE', 'STACK'):
        V = [_stream(root, s, model, split, seed, 'val_probs') for s in parts]
        if any(x is None for x in V):
            return None
        if kind == 'LFUSE':
            w = _learn_w(V, k)
            return {v: (T[0][v][0], (1 - w) * T[0][v][1] + w * T[1][v][1], T[0][v][2]) for v in keys}
        st = _stack(V, T, k)
        return None if st is None else {v: (T[0][v][0], st[v], T[0][v][2]) for v in keys}
    raise ValueError(spec)


def learned_weights(root, spec, models, splits, seeds, k=6):
    """The LFUSE weight chosen per backbone, fold and seed (reported in the supplement)."""
    import pandas as pd
    rows = []
    parts = spec.split(':', 1)[1].split('|')
    for m in models:
        for sp in splits:
            for sd in seeds:
                V = [_stream(root, s, m, sp, sd, 'val_probs') for s in parts]
                if all(x is not None for x in V):
                    rows.append(dict(model=m, split=sp, seed=sd, w_last=_learn_w(V, k), val_videos=len(V[0])))
    return pd.DataFrame(rows)


# ============================================================================ CARR: hook into maa.compare
def _find_orig_pooled():
    """maa's own _pooled, even after this module was loaded or reloaded before (also by an older version)."""
    f = maa._pooled
    while getattr(f, '__module__', maa.__name__) != maa.__name__:
        f = getattr(f, '_orig', None)
        if f is None:                                   # a wrapper without a link back: restore maa's original
            importlib.reload(maa)
            f = maa._pooled
    return f


_orig_pooled = _find_orig_pooled()


def _pooled(P, exp, aug, model, splits, seed):
    if exp in KINDS or (exp.startswith('W') and exp[1:].isdigit()):
        out = {}
        for sp in splits:
            r = spec_probs(f'{P.work}/maa/runs', f'{exp}:{aug}', model, sp, seed)
            if r is None:
                return None
            out.update({v: (y, int(np.argmax(p)), g) for v, (y, p, g) in r.items()})
        return out
    if '@' in aug and exp == 'X':                    # 'X' + 'exp@aug@model': a stream from another backbone
        e, a, mm = aug.split('@')
        return _orig_pooled(P, e, a, mm, splits, seed)
    return _orig_pooled(P, exp, aug, model, splits, seed)


_pooled._orig = _orig_pooled
maa._pooled = _pooled


# ============================================================================ SAFER comparison with any spec
def safer_compare(P, K, variants, bases, models, exp='S9', prot='SZ', seeds=(0, 1, 2), n_boot=2000, name='R_safer'):
    """Like maa_safer.fusion_compare, for any spec. Specs inside SAFER use bare aug names of experiment `exp`
    (e.g. 'A4', 'FUSE:A4|A4+U5', 'LFUSE:A4|A4+U5')."""
    import pandas as pd
    root = f'{P.work}/maa/runs'

    def full(spec):
        if ':' not in spec:
            return f'{exp}@{spec}'
        kind, rest = spec.split(':', 1)
        return kind + ':' + '|'.join(f'{exp}@{a}' for a in rest.split('|'))

    rng = np.random.default_rng(0)
    rows = []
    for m in models:
        for base in bases:
            for var in variants:
                if var == base:
                    continue
                pairs = []
                for sd in seeds:
                    b, v = spec_probs(root, full(base), m, prot, sd, K), spec_probs(root, full(var), m, prot, sd, K)
                    if b and v:
                        pairs.append((b, v))
                if not pairs:
                    continue
                keys = sorted(pairs[0][0])
                grp = np.array([pairs[0][0][x][2] for x in keys])
                for g in ('dis', 'nondis'):
                    idx = np.where(grp == g)[0]
                    if len(idx) == 0:
                        continue
                    Y = np.array([[pr[0][keys[i]][0] for i in idx] for pr in pairs])
                    PB = np.array([[int(np.argmax(pr[0][keys[i]][1])) for i in idx] for pr in pairs])
                    PV = np.array([[int(np.argmax(pr[1][keys[i]][1])) for i in idx] for pr in pairs])
                    fb = [_f1(Y[j], PB[j], K) for j in range(len(pairs))]
                    fv = [_f1(Y[j], PV[j], K) for j in range(len(pairs))]
                    bs = []
                    for _ in range(n_boot):
                        r = rng.integers(0, len(idx), len(idx))
                        bs.append(np.mean([_f1(Y[j, r], PV[j, r], K) - _f1(Y[j, r], PB[j, r], K) for j in range(len(pairs))]))
                    lo, hi = np.percentile(bs, [2.5, 97.5]) * 100
                    rows.append(dict(model=m, variant=var, base=base, group='wheelchair' if g == 'dis' else 'non-wheelchair',
                                     seeds=len(pairs), base_f1=round(np.mean(fb) * 100, 1),
                                     base_sd=round(np.std(fb, ddof=1) * 100, 1) if len(fb) > 1 else 0.0,
                                     variant_f1=round(np.mean(fv) * 100, 1),
                                     variant_sd=round(np.std(fv, ddof=1) * 100, 1) if len(fv) > 1 else 0.0,
                                     diff=round((np.mean(fv) - np.mean(fb)) * 100, 1), ci_lo=round(lo, 1),
                                     ci_hi=round(hi, 1), significant=bool(lo > 0 or hi < 0)))
    df = pd.DataFrame(rows)
    os.makedirs(f'{P.work}/maa/results', exist_ok=True)
    if len(df):
        df.to_csv(f'{P.work}/maa/results/{name}.csv', index=False)
    return df


# ============================================================================ CARR: mean +- sd table for any spec
def carr_table(P, specs, models, seeds=(0, 1, 2, 3, 4), name='R_table'):
    """Video macro-F1 (%) mean and sd over seeds, per protocol (CS and CL pooled over folds; CG) and group."""
    import pandas as pd
    prots = {'CS': ['CS1', 'CS2', 'CS3', 'CS4'], 'CL': ['CL1', 'CL2', 'CL3', 'CL4'], 'CG': ['CG']}
    rows = []
    for (exp, aug) in specs:
        for m in models:
            for prot, sps in prots.items():
                f = {'all': [], 'dis': [], 'nondis': []}
                for sd in seeds:
                    r = maa._pooled(P, exp, aug, m, sps, sd)
                    if not r:
                        continue
                    y = np.array([t[0] for t in r.values()])
                    p = np.array([t[1] for t in r.values()])
                    g = np.array([t[2] for t in r.values()])
                    for sub in f:
                        mk = np.ones(len(y), bool) if sub == 'all' else g == sub
                        if mk.sum():
                            f[sub].append(_f1(y[mk], p[mk], 6) * 100)
                row = dict(variant=f'{exp}:{aug}', model=m, protocol=prot, seeds=len(f['all']))
                for sub, v in f.items():
                    if v:
                        row[f'{sub}_mean'] = round(float(np.mean(v)), 1)
                        row[f'{sub}_sd'] = round(float(np.std(v, ddof=1)), 1) if len(v) > 1 else 0.0
                if row['seeds']:
                    rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(f'{P.work}/maa/results', exist_ok=True)
    if len(df):
        df.to_csv(f'{P.work}/maa/results/{name}.csv', index=False)
    return df


# ============================================================================ E2: data statistics for Eq. (2)
def u5_stats(seq, F, win=None, stride=None):
    """Box height / shoulder width per frame (box height = 1 in box coordinates) and the share of 64-frame windows
    in which the body reference falls back to the box frame (fewer than 2 valid frames or width < 0.03)."""
    import pandas as pd
    import augs as AG
    win, stride = win or maa.CFG['WIN'], stride or maa.CFG['STRIDE']
    rows, ratio = [], {'dis': [], 'nondis': []}
    for v, x in seq.items():
        x = np.asarray(x)
        g = F['videos'][v]['group']
        ok = (x[:, AG.LSHO, 2] > 0) & (x[:, AG.RSHO, 2] > 0)
        sw = np.linalg.norm(x[ok, AG.LSHO, :2] - x[ok, AG.RSHO, :2], axis=1)
        ratio[g] += list(1.0 / sw[sw > 1e-3])
        for s in range(0, max(1, len(x) - win + 1), stride):
            w = x[s:s + win]
            k = (w[:, AG.LSHO, 2] > 0) & (w[:, AG.RSHO, 2] > 0)
            med = np.median(np.linalg.norm(w[k, AG.LSHO, :2] - w[k, AG.RSHO, :2], axis=1)) if k.sum() else 0
            rows.append(dict(video=v, group=g, owner=F['videos'][v]['owner'], valid=int(k.sum()),
                             fallback=bool(k.sum() < 2 or med < 0.03)))
    W = pd.DataFrame(rows)
    out = []
    for g, r in ratio.items():
        r = np.array(r)
        if len(r):
            out.append(dict(group=g, frames=len(r), ratio_median=round(float(np.median(r)), 2),
                            ratio_q25=round(float(np.percentile(r, 25)), 2), ratio_q75=round(float(np.percentile(r, 75)), 2),
                            windows=int((W.group == g).sum()),
                            fallback_pct=round(float(W[W.group == g].fallback.mean() * 100), 2)))
    return pd.DataFrame(out), W.groupby(['group', 'owner']).fallback.mean().mul(100).round(2).reset_index()
