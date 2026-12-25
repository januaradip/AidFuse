"""
Revision R2-11 (E5): cross-dataset transfer between SAFER-Activities and CARR.

The two datasets share no activity class (CARR: shelf interactions; SAFER: postures and transitions), so the
transfer is done at the level of the representation: a network trained on one dataset initialises the network
of the other, the classifier layer is replaced, and the whole network is fine-tuned with the usual recipe.
The pretrained networks already exist; no pretraining is repeated.

  X1  SAFER -> CARR   init: runs/S9/<aug>/<model>/SZ/s<seed>/best.pt      fine-tune + test: CARR CG
  X2  CARR  -> SAFER  init: runs/S3/A4 or S3b/A4+U5/<model>/CG/s<seed>    fine-tune + test: SAFER SZ
                      (CARR CG training set: no aid users)

Baselines trained from scratch with the same recipe: S3/S3b on CARR CG and S9 on SAFER SZ (same seeds).
"""
import os, time
import numpy as np

import maa
import maa_safer as S
from carr import common as C

SRC_CARR = {'A4': ('S3', 'A4'), 'A4+U5': ('S3b', 'A4+U5')}


def src_ckpt(P, u):
    if u['exp'] == 'X1':
        return f"{P.work}/maa/runs/S9/{u['aug']}/{u['model']}/SZ/s{u['seed']}/best.pt"
    e, a = SRC_CARR[u['aug']]
    return f"{P.work}/maa/runs/{e}/{a}/{u['model']}/CG/s{u['seed']}/best.pt"


def init_from(net, path):
    """Copy every pretrained tensor whose name and shape match (all but the classifier layer)."""
    import torch
    sd = torch.load(path, map_location='cpu', weights_only=False)
    sd = sd.get('model', sd)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    own = net.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    if len(keep) < 0.8 * len(own):
        raise RuntimeError(f'only {len(keep)} of {len(own)} tensors match in {path}')
    own.update(keep)
    net.load_state_dict(own)
    return len(keep), len(own)


def _cfg(m, epochs, patience):
    CF = maa.CFG
    return dict(epochs=epochs, lr=CF['LR'][m], wd=CF['WD'], batch=CF['BATCH'][m], accum=CF['ACCUM'][m],
                patience=patience, workers=CF['WORKERS'], warmup=CF['WARMUP'], amp=True)


def run_x1(P, F, seq, u):
    import torch
    rdir = maa.unit_dir(P, u)
    C.seed_everything(u['seed'])
    torch.backends.cudnn.benchmark = True
    parts = C.load_split(P, u['split'])
    tr, va, te = (maa.make_windows(parts[k], seq) for k in ('train', 'val', 'test'))
    m, src = u['model'], src_ckpt(P, u)
    net = maa.build(m)
    n, tot = init_from(net, src)
    C.log(f'init from {src}: {n}/{tot} tensors')
    cfg = _cfg(m, maa.CFG['EPOCHS'], maa.CFG['PATIENCE'])
    t0 = time.time()
    C.train_classifier(rdir, net, maa.SkelDS(tr, seq, F, True, u['aug']), maa.SkelDS(va, seq, F, False, u['aug']), cfg)
    res = maa.evaluate(rdir, maa.build(m), maa.SkelDS(te, seq, F, False, u['aug']), F, cfg)
    res.update(u, init=os.path.relpath(src, P.work), init_tensors=n, minutes=round((time.time() - t0) / 60, 1),
               gpu=torch.cuda.get_device_name(0))
    C.save_json(res, f'{rdir}/DONE.json')
    C.log(f"{maa.unit_tag(u)} -> video macro-F1 {res['vid_f1_all']:.4f} (aid {res.get('vid_f1_dis', float('nan')):.4f})")


def run_x2(P, seq, F, prots, K, u):
    import torch
    rdir = S.unit_dir(P, u)
    C.seed_everything(u['seed'])
    torch.backends.cudnn.benchmark = True
    parts = prots[u['split']]
    tr = S.windows(parts['train'], seq, S.TRAIN_WIN_PER_SEG)
    va = S.windows(parts['val'], seq, S.EVAL_WIN_PER_SEG)
    te = S.windows(parts['test'], seq, S.EVAL_WIN_PER_SEG)
    m, src = u['model'], src_ckpt(P, u)
    net = S.build_k(m, K)
    n, tot = init_from(net, src)
    C.log(f'init from {src}: {n}/{tot} tensors')
    cfg = _cfg(m, 40, 8)                                   # SAFER recipe of maa_safer.run_unit
    t0 = time.time()
    C.train_classifier(rdir, net, maa.SkelDS(tr, seq, F, True, u['aug']), maa.SkelDS(va, seq, F, False, u['aug']), cfg)
    res = maa.evaluate(rdir, S.build_k(m, K), maa.SkelDS(te, seq, F, False, u['aug']), F, cfg)
    res.update(u, init=os.path.relpath(src, P.work), init_tensors=n, minutes=round((time.time() - t0) / 60, 1),
               gpu=torch.cuda.get_device_name(0))
    C.save_json(res, f'{rdir}/DONE.json')
    C.log(f"{u} -> wheelchair {res.get('vid_f1_dis', float('nan')):.4f}, non-wheelchair {res.get('vid_f1_nondis', float('nan')):.4f}")


def execute(P, todo, fn):
    """Same claiming as maa.execute: several sessions can run the same list in parallel."""
    import random
    todo = list(todo)
    random.Random(C.SESSION).shuffle(todo)
    for u in todo:
        rdir = maa.unit_dir(P, u)
        if os.path.exists(f'{rdir}/DONE.json'):
            continue
        if not os.path.exists(src_ckpt(P, u)):
            C.log(f'SKIP {maa.unit_tag(u)}: pretrained checkpoint not found ({src_ckpt(P, u)})')
            continue
        if not C.claim_run(rdir):
            continue
        if maa._done_elsewhere(rdir):
            C.release_run(rdir)
            continue
        C.log(f'===== {maa.unit_tag(u)} =====')
        try:
            fn(u)
        finally:
            C.release_run(rdir)
    left = [u for u in todo if not os.path.exists(f'{maa.unit_dir(P, u)}/DONE.json')]
    C.log(f'Session finished. Open units: {len(left)}')
    return left
