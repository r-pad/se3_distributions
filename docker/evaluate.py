"""Log likelihood of the ground-truth orientation for the released DenseFusion networks (Tables I and II).

Steps: features (GPU), pose_check (CPU), likelihood (GPU), report (CPU). The GPU steps
keep the finished objects, so that a stopped run can be continued.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from dense_fusion.network import PoseNet
from object_pose_utils.datasets.image_processing import ImageNormalizer
from object_pose_utils.datasets.pose_dataset import OutputTypes as otypes
from object_pose_utils.datasets.pose_dataset import PoseDataError
from object_pose_utils.datasets.ycb_dataset import YcbDataset
from object_pose_utils.utils import to_np
from object_pose_utils.utils.interpolation import TetraInterpolation
from se3_distributions.losses.bingham_loss import duelLikelihood, isoLikelihood
from se3_distributions.losses.loglik_loss import evaluateFeature
from se3_distributions.models.bingham_networks import DuelBingham, IsoBingham
from se3_distributions.models.compare_networks import SigmoidCompareNet
from se3_distributions.utils.evaluation_utils import fullEvaluateDenseFusion

SYMMETRIC = (13, 16, 19, 20, 21)
FLOOR = 1e-6
PAPER = {  # non-symmetric, symmetric, all
    'bingham_iso': (2.80, -3.81, 1.72),
    'learned_comparison': (1.18, -5.54, 0.08),
    'learned_comparison_gt_masks': (1.97, -0.18, 1.61),
    'bingham_full': (2.56, -4.18, 1.46),
    'cosine': (-1.90, -2.23, -1.95)}
REQUIRED = ('bingham_iso', 'learned_comparison', 'learned_comparison_gt_masks')
TOLERANCE = (0.30, 0.70, 0.30)


class Examples(torch.utils.data.Dataset):
    """The authors' data set as set up in their notebooks; None where there is no usable mask."""

    def __init__(self, root, obj, posecnn_masks):
        self.data = YcbDataset(root, mode='test', object_list=[obj],
                               output_data=[otypes.OBJECT_LABEL, otypes.QUATERNION, otypes.TRANSLATION,
                                            otypes.IMAGE_CROPPED, otypes.DEPTH_POINTS_MASKED_AND_INDEXES],
                               resample_on_error=False, add_syn_background=False, add_syn_noise=False,
                               use_posecnn_data=posecnn_masks, postprocessors=[ImageNormalizer()],
                               image_size=[640, 480], num_points=1000)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        try:
            item = self.data[i]
        except (IndexError, PoseDataError):  # get_bbox_label on an empty mask
            return None
        return None if len(item[0]) == 0 else item


def seed_worker(i):
    np.random.seed(i)


def features(args):
    model = PoseNet(num_points=1000, num_obj=21)
    model.load_state_dict(torch.load(args.densefusion, map_location='cpu'))
    model.cuda().eval()
    for masks in ('est', 'gt'):
        for obj in range(1, 22):
            path = '{}/feat_{}_{:02d}.npz'.format(args.out, masks, obj)
            if os.path.exists(path):
                continue
            examples = Examples(args.dataset, obj, masks == 'est')
            loader = torch.utils.data.DataLoader(examples, batch_size=None, num_workers=args.workers,
                                                 worker_init_fn=seed_worker)
            rows = {k: [] for k in ('index', 'q_gt', 't_gt', 'q', 't', 'local', 'global')}
            with torch.no_grad():
                for i, item in enumerate(loader):
                    if item is None:
                        continue
                    label, q_gt, t_gt, img, points, choose = item
                    res = fullEvaluateDenseFusion(model, img, points, choose, label)
                    # copies: a view would keep the worker's shared memory and its file open
                    values = (i, to_np(q_gt).copy(), to_np(t_gt).copy(), res[0], res[1], res[3], to_np(res[9])[0])
                    for key, value in zip(rows, values):
                        rows[key].append(value)
            np.savez(path, total=len(examples), **{k: np.array(v) for k, v in rows.items()})
            print('features', masks, obj, len(rows['q']), '/', len(examples), '%.0f s' % (time.time() - args.start), flush=True)


def random_quaternions(n, seed=0):
    q = np.random.RandomState(seed).normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def likelihood(args):
    def load(net, name):
        net.load_state_dict(torch.load('{}/{}'.format(args.weights, name), map_location='cpu'))
        return net.cuda().eval()
    iso = load(IsoBingham(1408, 21), 'bingham_iso_df.pth')
    full = load(DuelBingham(1408, 21), 'bingham_full_df.pth')
    comp = load(SigmoidCompareNet(1024, 21), 'feature_comparison_df.pth')
    interp = TetraInterpolation(2)
    with open(args.dataset + '/image_sets/classes.txt') as f:
        classes = [''] + f.read().split()
    vertices = np.asarray(to_np(torch.load('{}/{}_vertices.pt'.format(args.grid, classes[1]), map_location='cpu')))
    own = interp.kd_grid.grid.vertices
    print('grid file against S3 grid, max difference (q and -q are the same): {:.1e}'.format(
        np.minimum(np.abs(vertices - own).max(1), np.abs(vertices + own).max(1)).max()))
    samples = random_quaternions(20000)
    for masks in ('est', 'gt'):
        for obj in range(1, 22):
            path = '{}/lik_{}_{:02d}.npz'.format(args.out, masks, obj)
            if os.path.exists(path):
                continue
            data = np.load('{}/feat_{}_{:02d}.npz'.format(args.out, masks, obj))
            grid = torch.load('{}/feat_global_{}_features.pt'.format(args.grid, classes[obj]), map_location='cpu')
            unit = torch.nn.functional.normalize(grid.cuda().float(), dim=1)
            label = torch.LongTensor([obj])
            rows = {k: [] for k in ('bingham_iso', 'bingham_full', 'learned_comparison', 'cosine', 'sigma')}
            integrals = []
            with torch.no_grad():
                for n in range(len(data['q'])):
                    q_gt = data['q_gt'][n].astype(np.float32)
                    q_var = torch.from_numpy(q_gt).unsqueeze(0).cuda()
                    mean = torch.from_numpy(data['q'][n]).float().cuda()
                    local = torch.from_numpy(data['local'][n]).view(1, -1, 1).cuda()
                    glob = torch.from_numpy(data['global'][n]).view(1, -1).cuda()
                    index = (label - 1).unsqueeze(0).cuda()
                    sigma = iso(local, index)
                    duel, z = full(local, index)
                    rows['sigma'].append(sigma[0, 0].item())
                    rows['bingham_iso'].append(isoLikelihood(mean, sigma[0, 0])(q_var).item())
                    rows['bingham_full'].append(duelLikelihood(mean, duel[0, 0], z[0])(q_var).item())
                    hist = to_np(evaluateFeature(comp, label, glob, {obj: grid}).flatten())
                    interp.setValues(hist / hist.sum())
                    rows['learned_comparison'].append(interp.smooth(q_gt).item())
                    if n == 0:
                        integrals.append(interp.smooth(samples).mean() * np.pi ** 2)
                    interp.setValues(to_np(unit.mv(torch.nn.functional.normalize(glob, dim=1)[0])))
                    rows['cosine'].append(interp.smooth(q_gt).item())
            np.savez(path, integral=integrals, **{k: np.array(v) for k, v in rows.items()})
            print('likelihood', masks, obj, len(rows['sigma']), 'integral %.3f' % integrals[0],
                  '%.0f s' % (time.time() - args.start), flush=True)


def rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def own_iso_log_density(q, mean, sigma):
    """Isotropic Bingham on SO(3), normalised by numerical integration (independent of libbingham)."""
    theta = (np.arange(20000) + 0.5) * np.pi / 20000
    s2 = np.sin(theta) ** 2
    norm = np.array([4 * np.pi * np.mean(s2 * np.exp(-s * s2)) * np.pi / 2 for s in sigma])
    dot = np.sum(q * mean, 1) / np.linalg.norm(mean, axis=1) / np.linalg.norm(q, axis=1)
    return -sigma * (1 - dot ** 2) - np.log(norm)


def area_under_curve(errors, limit=0.1):
    """Area under the accuracy-threshold curve up to 10 cm, in per cent (missed objects = infinite error)."""
    return 100 * np.mean(np.clip(1 - np.asarray(errors) / limit, 0, 1))


def group_means(values):
    non = np.concatenate([v for o, v in values.items() if o not in SYMMETRIC])
    sym = np.concatenate([v for o, v in values.items() if o in SYMMETRIC])
    return non.mean(), sym.mean(), np.concatenate([non, sym]).mean()


def pose_check(args):
    """DenseFusion's own accuracy: independent of the distributions, sensitive to a wrong ground-truth frame."""
    with open(args.dataset + '/image_sets/classes.txt') as f:
        classes = [''] + f.read().split()
    angles, adds, aucs = [], [], []
    print('obj  used/total  median ang  mean ang (deg)  ADD (m)  ADD-S AUC')
    for obj in range(1, 22):
        data = np.load('{}/feat_est_{:02d}.npz'.format(args.out, obj))
        points = np.loadtxt('{}/models/{}/points.xyz'.format(args.dataset, classes[obj]))
        points = points[np.random.RandomState(0).permutation(len(points))[:1000]]
        ang, add, add_s = [], [], []
        for n in range(len(data['q'])):
            true = points.dot(rotation(data['q_gt'][n]).T) + data['t_gt'][n]
            pred = points.dot(rotation(data['q'][n]).T) + data['t'][n]
            dot = abs(np.dot(data['q_gt'][n], data['q'][n])) / np.linalg.norm(data['q_gt'][n])
            ang.append(np.degrees(2 * np.arccos(min(1., dot))))
            add.append(np.linalg.norm(true - pred, axis=1).mean())
            add_s.append(cKDTree(pred).query(true)[0].mean())
        missed = [np.inf] * (int(data['total']) - len(add_s))
        aucs.append(area_under_curve(add_s + missed))
        print('{:3d} {:5d}/{:5d} {:9.2f} {:9.2f} {:12.4f} {:9.1f}'.format(
            obj, len(ang), int(data['total']), np.median(ang), np.mean(ang), np.mean(add), aucs[-1]))
        if obj not in SYMMETRIC:
            angles += ang
            adds += add
    print('[check] non-symmetric: mean angular error {:.2f} deg (paper 21.68), ADD {:.4f} m (paper 0.0155)'.format(
        np.mean(angles), np.mean(adds)))
    print('[check] ADD-S AUC, mean over 21 objects: {:.1f} (DenseFusion paper, per-pixel: 91.2)'.format(np.mean(aucs)))


def report(args):
    table, own, per_object = {}, {}, {}
    for masks in ('est', 'gt'):
        liks = {o: np.load('{}/lik_{}_{:02d}.npz'.format(args.out, masks, o)) for o in range(1, 22)}
        names = ('bingham_iso', 'bingham_full', 'learned_comparison', 'cosine')
        for name in names:
            values = {o: np.log(np.maximum(liks[o][name], FLOOR)) for o in liks}
            key = name + ('_gt_masks' if masks == 'gt' else '')
            table[key] = group_means(values)
            per_object[key] = {o: round(float(v.mean()), 3) for o, v in values.items()}
        if masks == 'est':
            for o in liks:
                data = np.load('{}/feat_est_{:02d}.npz'.format(args.out, o))
                own[o] = np.maximum(own_iso_log_density(data['q_gt'], data['q'], liks[o]['sigma']), np.log(FLOOR))
        print('[check] {} masks: {} instances, histogram integral over SO(3) {:.3f} .. {:.3f}, sigma max {:.0f}'.format(
            masks, sum(len(liks[o]['sigma']) for o in liks), min(float(liks[o]['integral'][0]) for o in liks),
            max(float(liks[o]['integral'][0]) for o in liks), max(liks[o]['sigma'].max() for o in liks)))
    print('[check] bingham_iso with own normalisation: {:.2f} {:.2f} {:.2f}'.format(*group_means(own)))
    failed, criteria = [], []
    print('{:32s} {:>22s} {:>22s}'.format('mean log likelihood', 'non-sym / sym / all', 'paper'))
    for key, got in table.items():
        ref = PAPER.get(key)
        print('{:32s} {:6.2f} {:6.2f} {:6.2f}    {}'.format(key, *got, '%6.2f %6.2f %6.2f' % ref if ref else '-'))
        if key in REQUIRED:
            for group, value, printed, limit in zip(('non-sym', 'sym', 'all'), got, ref, TOLERANCE):
                inside = abs(value - printed) <= limit
                criteria.append('[criterion] {:28s} {:8s} {:6.2f}, paper {:6.2f} +- {:.2f}: {}'.format(
                    key, group, value, printed, limit, 'OK' if inside else 'FAIL'))
                if not inside:
                    failed.append('%s/%s' % (key, group))
    print('\n'.join(criteria))
    with open(args.out + '/report.json', 'w') as f:
        json.dump({'table': table, 'per_object': per_object}, f, indent=1)
    print('[demo] RESULT: ' + ('PASS' if not failed else 'FAIL (outside tolerance: %s)' % ', '.join(failed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('features', 'pose_check', 'likelihood', 'report'))
    parser.add_argument('--dataset', default='/data/ycb')
    parser.add_argument('--densefusion', default='/data/weights/pose_model_26_0.012863246640872631.pth')
    parser.add_argument('--weights', default='/data/weights')
    parser.add_argument('--grid', default='/data/weights/dense_fusion_features/grid')
    parser.add_argument('--out', default='/data/out')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.start = time.time()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    {'features': features, 'pose_check': pose_check, 'likelihood': likelihood, 'report': report}[args.step](args)


if __name__ == '__main__':
    main()
