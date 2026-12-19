"""Pre-compute deep hypercolumn features (ResNet-50, ImageNet, timm 'resnet50.a1_in1k'):
layer2 (stride 8) + upsampled layer3 (stride 16), per-image PCA to 32 dims, cached at stride 8.
usage: python deep_features.py OUTDIR img1 img2 ..."""
import os, sys, numpy as np, torch, timm
import torch.nn.functional as Fn
from skimage import io
torch.set_num_threads(2)
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])
_model = None


def model():
    global _model
    if _model is None:
        _model = timm.create_model('resnet50.a1_in1k', pretrained=True, features_only=True, out_indices=(2, 3)).eval()
    return _model


def feature_map(img, dims=32):
    H, W = img.shape[:2]
    x = (img[..., :3] / 255.0 - MEAN) / STD
    x = torch.tensor(x.transpose(2, 0, 1)[None], dtype=torch.float32)
    with torch.no_grad():
        f2, f3 = model()(x)
        f3 = Fn.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        f = torch.cat([f2, f3], 1)[0].numpy()  # C x h x w
    C, h, w = f.shape
    X = f.reshape(C, -1).T
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = (X @ Vt[:dims].T).reshape(h, w, dims)
    return Z.astype(np.float16)


if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for p in sys.argv[2:]:
        key = os.path.splitext(os.path.basename(p))[0]
        fn = f'{out}/{key}.npy'
        if not os.path.exists(fn):
            np.save(fn, feature_map(io.imread(p)))
    print('done', len(sys.argv) - 2)
