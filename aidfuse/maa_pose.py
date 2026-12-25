"""
MAA revision (CMC round 1), E7/E8: robustness of AidFuse to the pose estimator and to detected boxes.

E7  RTMPose-m (top-down, rtmlib/ONNX, COCO-17) on the ANNOTATED boxes          -> <work>/cache/pose_rtm/<video>.npz
E8  YOLOv8m-Pose + ByteTrack on full frames; the track that overlaps the annotation most in the video is taken
    as the target (annotations used for the label only); keypoints are normalised by the DETECTED box
                                                                                   -> <work>/cache/pose_det/<video>.npz
Each video is claimed by one session (lock file), so many Colab sessions can extract in parallel.
"""
import os, io, json, time
import numpy as np

import maa
from maa import C

RTM_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
           'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip')
LOCK_TTL = 1800


def _claim(d, v):
    lock = f'{d}/{v}.lock'
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < LOCK_TTL:
        try:
            if json.load(open(lock)).get('session') != C.SESSION:
                return False
        except Exception:
            return False
    C.save_json({'session': C.SESSION}, lock)
    return True


def _release(d, v):
    try:
        os.remove(f'{d}/{v}.lock')
    except OSError:
        pass


def _save(path, **arrs):
    b = io.BytesIO()
    np.savez_compressed(b, **arrs)
    C.atomic_write_bytes(path, b.getvalue())


def _gt_xyxy(F, f, W, H):
    x, y, w, h = F['frames'][f]['box']
    return np.array([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], np.float32)


def _iou(a, b):
    x1, y1 = np.maximum(a[..., 0], b[..., 0]), np.maximum(a[..., 1], b[..., 1])
    x2, y2 = np.minimum(a[..., 2], b[..., 2]), np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return np.where(ua > 0, inter / np.maximum(ua, 1e-9), 0)


def done(P, F, kind):
    d = f'{P.cache}/pose_{kind}'
    return [v for v in F['videos'] if os.path.exists(f'{d}/{v}.npz')]


# ============================================================================ E7: RTMPose-m on annotated boxes
def extract_rtm(P, F, order=None):
    import torch                                   # loads the CUDA/cuDNN libraries that onnxruntime-gpu needs
    import onnxruntime as ort
    from concurrent.futures import ThreadPoolExecutor
    from rtmlib import RTMPose
    try:
        ort.preload_dlls()
    except Exception:
        pass
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise SystemExit('onnxruntime has no CUDA provider in this session; RTMPose would run on the CPU. '
                         'Restart the session (Runtime -> Restart session) and run all again.')
    d = f'{P.cache}/pose_rtm'
    os.makedirs(d, exist_ok=True)
    # rtmlib normalises with RGB means and does not reorder channels, so the image is passed as RGB
    pose = RTMPose(onnx_model=RTM_URL, model_input_size=(192, 256), backend='onnxruntime', device='cuda')
    used = pose.session.get_providers() if hasattr(pose, 'session') else []
    print('RTMPose providers:', used)
    if used and used[0] != 'CUDAExecutionProvider':
        raise SystemExit(f'RTMPose runs on {used[0]}, not on the GPU. Disconnect and delete the runtime, then run all again.')
    store = C.ImageStore(P)
    pool = ThreadPoolExecutor(4)
    vids = order or sorted(F['videos'])
    n = 0
    for v in vids:
        out = f'{d}/{v}.npz'
        if os.path.exists(out) or not _claim(d, v):
            continue
        files = F['videos'][v]['files']
        kp = np.zeros((len(files), 17, 3), np.float32)
        size = (1, 1)
        for s in range(0, len(files), 32):
            chunk = files[s:s + 32]
            imgs = list(pool.map(lambda f: np.asarray(store.open(f, draft=(1280, 1280))), chunk))
            for j, (f, im) in enumerate(zip(chunk, imgs)):
                H, W = im.shape[:2]
                size = (W, H)
                k, sc = pose(im, bboxes=[_gt_xyxy(F, f, W, H).tolist()])
                kp[s + j, :, 0] = k[0][:, 0] / W
                kp[s + j, :, 1] = k[0][:, 1] / H
                kp[s + j, :, 2] = np.clip(sc[0], 1e-3, 1.0)
            C.save_json({'session': C.SESSION}, f'{d}/{v}.lock')      # heartbeat
        _save(out, kp=kp, matched=np.ones(len(files), bool), size=np.array(size))
        _release(d, v)
        n += 1
        if n % 10 == 0:
            C.log(f'RTMPose: {len(done(P, F, "rtm"))}/{len(F["videos"])} videos')
    return n


# ============================================================================ E8: YOLOv8m-Pose + ByteTrack, detected boxes
def extract_det(P, F, order=None):
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics import YOLO
    d = f'{P.cache}/pose_det'
    os.makedirs(d, exist_ok=True)
    model = YOLO('yolov8m-pose.pt')
    store = C.ImageStore(P)
    pool = ThreadPoolExecutor(4)
    vids = order or sorted(F['videos'])
    n = 0
    for v in vids:
        out = f'{d}/{v}.npz'
        if os.path.exists(out) or not _claim(d, v):
            continue
        files = F['videos'][v]['files']
        T = len(files)
        tracks = {}                                             # id -> {t: (box xyxy px, kp 17x3 px)}
        any_iou = np.zeros(T, np.float32)
        gt = np.zeros((T, 4), np.float32)
        size = (1, 1)
        for s in range(0, T, 16):
            chunk = files[s:s + 16]
            imgs = list(pool.map(lambda f: store.open(f, draft=(1280, 1280)), chunk))
            for j, (f, im) in enumerate(zip(chunk, imgs)):
                t = s + j
                r = model.track(im, imgsz=640, conf=0.1, persist=t > 0, tracker='bytetrack.yaml',
                                verbose=False, half=True)[0]
                H, W = r.orig_shape
                size = (W, H)
                gt[t] = _gt_xyxy(F, f, W, H)
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                bx = r.boxes.xyxy.cpu().numpy()
                any_iou[t] = _iou(bx, gt[t][None]).max()
                if r.boxes.id is None:
                    continue
                ids = r.boxes.id.cpu().numpy().astype(int)
                kd = r.keypoints.data.cpu().numpy()
                for i, tid in enumerate(ids):
                    tracks.setdefault(tid, {})[t] = (bx[i], kd[i])
            C.save_json({'session': C.SESSION}, f'{d}/{v}.lock')      # heartbeat
        # the target = track with the largest summed IoU with the annotation (label assignment only)
        best, score = None, 0.0
        for tid, tr in tracks.items():
            ts = np.array(list(tr))
            sc = _iou(np.stack([tr[t][0] for t in ts]), gt[ts]).sum()
            if sc > score:
                best, score = tid, sc
        kp = np.zeros((T, 17, 3), np.float32)
        box = np.zeros((T, 4), np.float32)                      # detected box, xyxy normalised by W, H
        has = np.zeros(T, bool)
        if best is not None:
            W, H = size
            for t, (b, k) in tracks[best].items():
                box[t] = b / np.array([W, H, W, H], np.float32)
                kp[t, :, 0], kp[t, :, 1], kp[t, :, 2] = k[:, 0] / W, k[:, 1] / H, k[:, 2]
                has[t] = True
        W, H = size
        tiou = np.zeros(T, np.float32)
        if has.any():
            tiou[has] = _iou(box[has] * np.array([W, H, W, H]), gt[has])
        hr = np.zeros(T, np.float32)
        hr[has] = (box[has, 3] - box[has, 1]) * H / np.maximum(gt[has, 3] - gt[has, 1], 1e-3)
        _save(out, kp=kp, box=box, has=has, size=np.array(size), track_iou=tiou, any_iou=any_iou, height_ratio=hr,
              n_tracks=np.array(len(tracks)))
        _release(d, v)
        n += 1
        if n % 10 == 0:
            C.log(f'YOLOv8m-Pose + ByteTrack: {len(done(P, F, "det"))}/{len(F["videos"])} videos')
    return n


# ============================================================================ sequences
def load_seq_kind(P, F, kind):
    """Box-normalised (T,17,3) sequences as in the CARR benchmark (box centre = 0, box height = 1).
    rtm: annotated boxes; det: detected boxes of the target track (frames without the track stay zero)."""
    cache = f'{P.cache}/seq_{kind}.pkl'
    if os.path.exists(cache):
        obj = C.load_pickle(cache)
        if len(obj['seq']) == len(F['videos']):
            return obj['seq']
    d = f'{P.cache}/pose_{kind}'
    seq = {}
    for v, meta in F['videos'].items():
        z = np.load(f'{d}/{v}.npz')
        kp, (W, H) = z['kp'].copy(), z['size']
        if kind == 'det':
            b = z['box'] * np.array([W, H, W, H])
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            bh = np.maximum(b[:, 3] - b[:, 1], 1e-3)
            valid = (kp[:, :, 2] > 0) & z['has'][:, None]
        else:
            boxes = np.array([F['frames'][f]['box'] for f in meta['files']], np.float32)
            cx, cy, bh = boxes[:, 0] * W, boxes[:, 1] * H, np.maximum(boxes[:, 3] * H, 1e-3)
            valid = kp[:, :, 2] > 0
        xs = (kp[:, :, 0] * W - cx[:, None]) / bh[:, None]
        ys = (kp[:, :, 1] * H - cy[:, None]) / bh[:, None]
        seq[v] = np.stack([np.where(valid, xs, 0), np.where(valid, ys, 0), np.where(valid, kp[:, :, 2], 0)],
                          -1).astype(np.float32)
    C.save_pickle(dict(seq=seq), cache)
    return seq


def det_stats(P, F):
    """Per video and per aid type: target-track recall (IoU >= 0.5), detection recall (any box, IoU >= 0.5),
    frames covered by the target track, median detected/annotated box-height ratio."""
    import pandas as pd
    AID = {'P07': 'wheelchair', 'P11': 'wheelchair', 'P08': 'crutches', 'P10': 'crutches', 'P13': 'crutches',
           'P09': 'cane', 'P12': 'cane'}
    rows = []
    for v, meta in F['videos'].items():
        z = np.load(f'{P.cache}/pose_det/{v}.npz')
        has = z['has']
        rows.append(dict(video=v, owner=meta['owner'], aid=AID.get(meta['owner'], 'none'), frames=len(has),
                         det_recall=float((z['any_iou'] >= 0.5).mean()), track_recall=float((z['track_iou'] >= 0.5).mean()),
                         track_cover=float(has.mean()),
                         height_ratio=float(np.median(z['height_ratio'][has])) if has.any() else np.nan,
                         n_tracks=int(z['n_tracks'])))
    V = pd.DataFrame(rows)
    S = V.groupby('aid').agg(videos=('video', 'size'), det_recall=('det_recall', 'mean'),
                             track_recall=('track_recall', 'mean'), track_cover=('track_cover', 'mean'),
                             height_ratio=('height_ratio', 'median'), tracks_per_video=('n_tracks', 'median'))
    return V, S.round(3)
