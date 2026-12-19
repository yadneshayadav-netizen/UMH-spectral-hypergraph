"""Dataset loaders returning (image, list of human label maps, deep feature map or None)."""
import os, glob, numpy as np, scipy.io as sio
from skimage import io

BSDS = './data/BSDS500/BSDS500/data'
WEIZ = {'weiz1': './data/weiz/one/1obj', 'weiz2': './data/weiz/two/2obj'}
DEEP = {'bsds': './data/deep_bsds', 'weiz1': './data/deep_weiz', 'weiz2': './data/deep_weiz'}


def ids(ds, split='test'):
    if ds == 'bsds':
        return sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{BSDS}/images/{split}/*.jpg'))
    return sorted(d for d in os.listdir(WEIZ[ds]) if os.path.isdir(f'{WEIZ[ds]}/{d}'))


def weiz_labels(path):
    a = io.imread(path)[..., :3].astype(int)
    red = (a[..., 0] == 255) & (a[..., 1] == 0) & (a[..., 2] == 0)
    blue = (a[..., 2] == 255) & (a[..., 0] == 0) & (a[..., 1] == 0)
    return (red * 1 + blue * 2).astype(np.int64)


def load(ds, iid, split='test', deep=False):
    if ds == 'bsds':
        img = io.imread(f'{BSDS}/images/{split}/{iid}.jpg')
        gt = sio.loadmat(f'{BSDS}/groundTruth/{split}/{iid}.mat')['groundTruth']
        gts = [gt[0, i]['Segmentation'][0, 0] for i in range(gt.shape[1])]
    else:
        d = f'{WEIZ[ds]}/{iid}'
        src = f'{d}/src_color/{iid}.png'
        img = io.imread(src if os.path.exists(src) else sorted(glob.glob(f'{d}/src_color/*'))[0])
        if img.ndim == 2: img = np.stack([img] * 3, -1)
        img = img[..., :3]
        gts = [weiz_labels(p) for p in sorted(glob.glob(f'{d}/human_seg/*.png'))]
    fm = None
    if deep:
        fn = f'{DEEP[ds]}/{iid}.npy'
        fm = np.load(fn) if os.path.exists(fn) else None
    return img, gts, fm


def object_fmeasure(seg, gts):
    """Alpert et al. (CVPR 2007)-style test: foreground of each object = pixels marked by >= 2 of the
    annotators (at least half of them when fewer than 3 are available); for each object take the best F-measure of a single segment; average over objects."""
    seg = seg.ravel(); out = []
    objs = sorted(set(np.unique(np.concatenate([g.ravel() for g in gts]))) - {0})
    for o in objs:
        fg = (np.sum([g.ravel() == o for g in gts], 0) >= int(np.ceil(len(gts) / 2)))
        if fg.sum() == 0: continue
        cnt = np.bincount(seg, minlength=seg.max() + 1)
        tp = np.bincount(seg[fg], minlength=seg.max() + 1)
        P = tp / np.maximum(cnt, 1); Rc = tp / fg.sum()
        F = np.where(P + Rc > 0, 2 * P * Rc / np.maximum(P + Rc, 1e-12), 0)
        out.append(F.max())
    return float(np.mean(out)) if out else np.nan
