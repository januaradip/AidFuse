"""
MAA revision (CMC round 1), E3: two recent skeleton backbones adapted to the 17 COCO keypoints.

InfoGCN  (Chi et al., CVPR 2022): self-attention graph convolution; official code (github.com/stnoah1/infogcn),
         k = 1 representation as in the official NTU command; trained with the same recipe as the other backbones
         (cross-entropy, AdamW), i.e. without the MMD regulariser of the original objective.
SkateFormer (Do and Kim, ECCV 2024): skeletal-temporal Transformer; official code (github.com/KAIST-VICLab/SkateFormer),
         COCO-17 split into six body-part groups of four joints (24 points with repeated anchor joints), learned
         joint-temporal embedding (index_t = False); same training recipe as the other backbones.
The two repositories both name their package `model`, so they are loaded one after the other and kept as module objects.
"""
import os, sys, importlib
import numpy as np
import torch
import torch.nn as nn

INFOGCN_DIR = os.environ.get('INFOGCN_DIR', '/content/infogcn')
SKATE_DIR = os.environ.get('SKATE_DIR', '/content/SkateFormer')

# COCO-17 tree rooted at the nose: (parent, child)
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
# SkateFormer body-part groups (4 joints each): right arm, left arm, right leg, left leg, head, torso
PARTS = [[6, 8, 10, 12], [5, 7, 9, 11], [12, 14, 16, 14], [11, 13, 15, 13], [0, 1, 2, 0], [3, 4, 5, 6]]
PART_IDX = [j for p in PARTS for j in p]

_MODS = {}


class CocoGraph:
    """Graph object in the format InfoGCN expects (num_node, A_outward_binary)."""
    def __init__(self, *a, **k):
        self.num_node = 17
        A = np.zeros((17, 17), np.float32)
        for p, c in EDGES:                       # outward edges (parent -> child), as in graph/tools.py
            A[p, c] = 1.
        self.A_outward_binary = A


def _load(repo, modname):
    """Import `model.<modname>` from one repository without clashing with the other one."""
    for k in [k for k in sys.modules if k == 'model' or k.startswith('model.') or k == 'utils']:
        del sys.modules[k]
    sys.path.insert(0, repo)
    try:
        mod = importlib.import_module(f'model.{modname}')
    finally:
        sys.path.remove(repo)
    for k in [k for k in sys.modules if k == 'model' or k.startswith('model.') or k == 'utils']:
        sys.modules[f'_ext_{os.path.basename(repo)}_{k}'] = sys.modules.pop(k)
    return mod


def _infogcn():
    if 'infogcn' not in _MODS:
        _MODS['infogcn'] = _load(INFOGCN_DIR, 'infogcn')
    return _MODS['infogcn']


def _skate():
    if 'skate' not in _MODS:
        _MODS['skate'] = _load(SKATE_DIR, 'SkateFormer')
    return _MODS['skate']


class InfoGCNNet(nn.Module):
    def __init__(self, num_class=6):
        super().__init__()
        IG = _infogcn()
        self.m = IG.InfoGCN(num_class=num_class, num_point=17, num_person=1, graph=f'{__name__}.CocoGraph',
                            in_channels=3, drop_out=0, num_head=3, noise_ratio=0.5, k=1, gain=3)
        self.m.A_vector = self.m.A_vector.float()     # numpy eye is float64 in the official get_A

    def forward(self, x):                          # x: (N, 3, T, 17)
        y, _ = self.m(x.unsqueeze(-1))
        return y


class SkateFormerNet(nn.Module):
    def __init__(self, num_class=6, T=64):
        super().__init__()
        SF = _skate()
        self.register_buffer('idx', torch.tensor(PART_IDX))
        self.m = SF.SkateFormer(in_channels=3, depths=(2, 2, 2, 2), channels=(96, 192, 192, 192), num_classes=num_class,
                                embed_dim=96, num_people=1, num_frames=T, num_points=len(PART_IDX), kernel_size=7,
                                num_heads=32, type_1_size=(8, 4), type_2_size=(8, 6), type_3_size=(8, 4),
                                type_4_size=(8, 6), attn_drop=0.5, head_drop=0.0, rel=True, drop_path=0.2,
                                mlp_ratio=4.0, index_t=False)

    def forward(self, x):                          # x: (N, 3, T, 17)
        x = x.index_select(3, self.idx).unsqueeze(-1)
        return self.m(x, None)


def build(name, num_class=6):
    if name == 'InfoGCN':
        return InfoGCNNet(num_class)
    if name == 'SkateFormer':
        return SkateFormerNet(num_class)
    raise ValueError(name)
