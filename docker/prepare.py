"""Lay the BOP copy of the YCB-Video key frames out as the authors' YcbDataset expects.

BOP moved the object frames, so the ground truth is converted back. The rigid
transform of each object is measured on training frames for which both the
original annotation (*-meta.mat in the authors' ycb_data.zip) and the BOP one
(scene_gt.json) are public.
"""
import glob
import json
import os
import sys

import numpy as np
import scipy.io as scio
from PIL import Image


def bop_pose(entry):
    rot = np.array(entry['cam_R_m2c']).reshape(3, 3)
    return rot, np.array(entry['cam_t_m2c']) / 1000.


def average_rotation(rots):
    u, _, vt = np.linalg.svd(np.sum(rots, axis=0))
    return u.dot(np.diag([1, 1, np.linalg.det(u.dot(vt))])).dot(vt)


def angle(rot):
    return np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1)))


def measure_offsets(raw):
    found = {}
    for path in sorted(glob.glob(raw + '/ycb_data/data/*/*-meta.mat')):
        scene, frame = path.split('/')[-2], os.path.basename(path)[:6]
        with open('{}/train_gt_{:06d}.json'.format(raw, int(scene))) as f:
            entries = json.load(f)[str(int(frame))]
        meta = scio.loadmat(path)
        for i, obj in enumerate(meta['cls_indexes'].flatten()):
            same = [e for e in entries if e['obj_id'] == obj]
            if len(same) != 1:
                continue
            rot, trans = bop_pose(same[0])
            orig = meta['poses'][:, :, i]
            found.setdefault(int(obj), []).append(
                (rot.T.dot(orig[:, :3]), rot.T.dot(orig[:, 3] - trans)))
    offsets = {}
    for obj, pairs in sorted(found.items()):
        rot = average_rotation([p[0] for p in pairs])
        trans = np.median([p[1] for p in pairs], axis=0)
        spread_r = max(angle(rot.T.dot(p[0])) for p in pairs)
        spread_t = max(np.linalg.norm(trans - p[1]) for p in pairs)
        offsets[obj] = (rot, trans)
        print('object {:2d}: {:2d} frames, rotation {:7.2f} deg (spread {:.3f}), shift {:6.1f} mm (spread {:.2f})'.format(
            obj, len(pairs), angle(rot), spread_r, 1000 * np.linalg.norm(trans), 1000 * spread_t))
    return offsets


def read_ply_vertices(path):
    with open(path, 'rb') as f:
        data = f.read()
    end = data.index(b'end_header\n') + len(b'end_header\n')
    header = data[:end].decode('ascii', 'ignore').splitlines()
    count, props, active = 0, [], False
    for line in header:
        word = line.split()
        if word[0] == 'element':
            active = word[1] == 'vertex'
            count = int(word[2]) if active else count
        elif word[0] == 'property' and active:
            props.append((word[2], {'float': '<f4', 'uchar': 'u1', 'double': '<f8'}[word[1]]))
    if 'format ascii 1.0' in header:
        rows = data[end:].decode('ascii').splitlines()[:count]
        return np.array([r.split()[:3] for r in rows], dtype=float)
    vert = np.frombuffer(data, np.dtype(props), count, end)
    return np.stack([vert['x'], vert['y'], vert['z']], 1).astype(float)


def link(source, target):
    if not os.path.lexists(target):
        os.symlink(source, target)


def main(raw, bop, results, out):
    offsets = measure_offsets(raw)
    print('objects without an offset:', sorted(set(range(1, 22)) - set(offsets)))
    os.makedirs(out, exist_ok=True)
    link(raw + '/ycb_data/image_sets', out + '/image_sets')
    with open(raw + '/ycb_data/image_sets/classes.txt') as f:
        classes = f.read().split()
    for obj, (rot, trans) in offsets.items():
        points = read_ply_vertices('{}/models_eval/obj_{:06d}.ply'.format(bop, obj)) / 1000.
        os.makedirs('{}/models/{}'.format(out, classes[obj - 1]), exist_ok=True)
        np.savetxt('{}/models/{}/points.xyz'.format(out, classes[obj - 1]), (points - trans).dot(rot), fmt='%.6f')
    with open(raw + '/ycb_data/image_sets/keyframe.txt') as f:
        frames = f.read().split()
    truth = {}
    for i, name in enumerate(frames):
        scene, frame = name.split('/')
        if scene not in truth:
            with open('{}/{:06d}/scene_gt.json'.format(bop, int(scene))) as f:
                truth[scene] = json.load(f)
            os.makedirs('{}/data/{}'.format(out, scene), exist_ok=True)
        base, target = '{}/{:06d}'.format(bop, int(scene)), '{}/data/{}'.format(out, name)
        link('{}/rgb/{}.png'.format(base, frame), target + '-color.png')
        link('{}/depth/{}.png'.format(base, frame), target + '-depth.png')
        link('{}/{:06d}.mat'.format(results, i), target + '-posecnn.mat')
        label, poses, ids = np.zeros((480, 640), np.uint8), [], []
        for j, entry in enumerate(truth[scene][str(int(frame))]):
            obj = entry['obj_id']
            mask = np.array(Image.open('{}/mask_visib/{}_{:06d}.png'.format(base, frame, j)))
            label[mask > 0] = obj
            rot, trans = bop_pose(entry)
            off_r, off_t = offsets[obj]
            poses.append(np.hstack([rot.dot(off_r), (rot.dot(off_t) + trans)[:, None]]))
            ids.append(obj)
        Image.fromarray(label).save(target + '-label.png')
        scio.savemat(target + '-meta.mat', {'cls_indexes': np.array(ids)[:, None], 'poses': np.stack(poses, 2),
                                            'factor_depth': np.array([[10000]])})
    print('prepared', len(frames), 'frames')


if __name__ == '__main__':
    main(*sys.argv[1:5])
