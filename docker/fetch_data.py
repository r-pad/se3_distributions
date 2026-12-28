#!/usr/bin/env python3
"""Download everything the evaluation needs (about 3 GB, no login), into one folder.

Usage: python3 fetch_data.py <data>
Only the needed members of the large archives are read, through HTTP ranges:
the 2949 key frames of BOP's ycbv_test_all.zip, seven scene_gt.json of its
training archive, and the image lists and 28 annotations of the authors' ycb_data.zip.
"""
import io
import os
import shutil
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

DRIVE = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'
BOP = 'https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/'
TOOLBOX = 'https://raw.githubusercontent.com/yuxng/YCB_Video_toolbox/master/'
WEIGHTS = {'dfgrid.zip': DRIVE.format('1RrSlAKfra8qpC7lXa1Cq3iOZGyT21Mbc'),
           'dfw.zip': DRIVE.format('1agfqeGSQAACblT4MoL5HPQgfm8fTF_Ks'),
           'df_ckpt.zip': DRIVE.format('1gfOnOojzVdEwPzSaPmS3t3aJaQptbys6'),
           'posecnn.zip': TOOLBOX + 'results_PoseCNN_RSS2018.zip'}
YCB_DATA = DRIVE.format('1zvwVw4xIYJlzg1Fwglt0xiioKAIEkmwj')
SCENES = ('0040', '0085', '0087', '0088', '0089', '0090', '0091')


def open_url(url, first, last):
    if not url.startswith('https://'):
        raise ValueError(url)
    request = urllib.request.Request(url, headers={'Range': 'bytes=%d-%d' % (first, last)})
    return urllib.request.urlopen(request, timeout=300)


def read_range(url, first, last):
    for attempt in range(6):
        try:
            with open_url(url, first, last) as reply:
                return reply.read()
        except OSError as error:
            print('retry', error, flush=True)
            time.sleep(3 * (attempt + 1))
    raise OSError('giving up on ' + url[:80])


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        super().__init__()
        self.url, self.position = url, 0
        with open_url(url, 0, 0) as reply:
            self.size = int(reply.headers['Content-Range'].split('/')[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        data = read_range(self.url, self.position, self.position + count - 1)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def remote_zip(url, block=1 << 20):
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url), block))


def resolved(name):
    with open_url(BOP + name, 0, 0) as reply:
        return reply.geturl()


def save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def weights(out):
    for name, url in WEIGHTS.items():
        path = os.path.join(out, 'raw', name)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open_url(url, 0, 1 << 40) as reply, open(path + '.part', 'wb') as f:
                shutil.copyfileobj(reply, f, 1 << 20)
            os.rename(path + '.part', path)
    for name in ('dfgrid.zip', 'dfw.zip'):
        zipfile.ZipFile(os.path.join(out, 'raw', name)).extractall(os.path.join(out, 'weights'))
    zipfile.ZipFile(os.path.join(out, 'raw', 'posecnn.zip')).extractall(out)
    with zipfile.ZipFile(os.path.join(out, 'raw', 'df_ckpt.zip')) as z:
        for member in z.namelist():
            if '/ycb/pose_model' in member and not member.startswith('__MACOSX'):
                save(os.path.join(out, 'weights', os.path.basename(member)), z.read(member))


def original_annotations(out):
    z = remote_zip(YCB_DATA, 1 << 18)
    names = sorted(z.namelist())
    wanted = [n for n in names if n.startswith('image_sets/') and '#' not in n
              and ('keyframe' in n or 'classes' in n)]
    for scene in SCENES:
        meta = [n for n in names if n.startswith('data/' + scene) and n.endswith('-meta.mat')]
        wanted += meta[::max(1, len(meta) // 4)][:4]
    for name in wanted:
        z.extract(name, os.path.join(out, 'raw', 'ycb_data'))


def zip64_fields(extra, us, cs, offset, disk):
    q = 0
    while q + 4 <= len(extra):
        kind, length = struct.unpack('<HH', extra[q:q + 4])
        if kind == 1:
            k = q + 4
            if us == 0xffffffff:
                k += 8
            if cs == 0xffffffff:
                cs, k = struct.unpack('<Q', extra[k:k + 8])[0], k + 8
            if offset == 0xffffffff:
                offset, k = struct.unpack('<Q', extra[k:k + 8])[0], k + 8
            if disk == 0xffff:
                disk = struct.unpack('<I', extra[k:k + 4])[0]
        q += 4 + length
    return cs, offset, disk


def training_truth(out):
    """scene_gt.json of the training scenes, from the two-part archive ycbv_train_real.z01/.zip."""
    urls = [resolved('ycbv_train_real.z01'), resolved('ycbv_train_real.zip')]
    size = RemoteFile(urls[1]).size
    tail = read_range(urls[1], size - 66000, size - 1)
    record = struct.unpack('<4sQHHIIQQQQ', tail[tail.rfind(b'PK\x06\x06'):][:56])
    directory = read_range(urls[record[5]], record[9], record[9] + record[8] - 1)
    p = 0
    while directory[p:p + 4] == b'PK\x01\x02':
        h = struct.unpack('<4sHHHHHHIIIHHHHHII', directory[p:p + 46])
        name = directory[p + 46:p + 46 + h[10]].decode()
        if name.endswith('scene_gt.json') and name.split('/')[-2][2:] in SCENES:
            extra = directory[p + 46 + h[10]:p + 46 + h[10] + h[11]]
            packed, offset, disk = zip64_fields(extra, h[9], h[8], h[16], h[13])
            lengths = struct.unpack('<HH', read_range(urls[disk], offset, offset + 29)[26:30])
            start = offset + 30 + sum(lengths)
            data = read_range(urls[disk], start, start + packed - 1)
            save('{}/raw/train_gt_{}.json'.format(out, name.split('/')[-2]),
                 zlib.decompress(data, -15) if h[4] == 8 else data)
        p += 46 + h[10] + h[11] + h[12]


def frame_ranges(z):
    """First and last byte of each test frame: its files are stored one after the other."""
    ranges = {}
    for info in z.infolist():
        part = info.filename.split('/')
        if len(part) == 4 and info.filename.endswith('.png'):
            r = ranges.setdefault((part[1], part[3][:6]), [info.header_offset, 0])
            r[0] = min(r[0], info.header_offset)
            r[1] = max(r[1], info.header_offset + info.compress_size + 230 + len(info.filename))
    return ranges


def store_frame(out, url, key, first, last):
    done = '{}/bop/{}/.{}'.format(out, *key)
    if os.path.exists(done):
        return
    data, p = read_range(url, first, last), 0
    while data[p:p + 4] == b'PK\x03\x04':
        h = struct.unpack('<4sHHHHHIIIHH', data[p:p + 30])
        part = data[p + 30:p + 30 + h[9]].decode().split('/')
        start = p + 30 + h[9] + h[10]
        p = start + h[7]
        if p > len(data):
            break
        if part[2] in ('rgb', 'depth', 'mask_visib') and part[3][:6] == key[1]:
            body = zlib.decompress(data[start:p], -15) if h[3] == 8 else data[start:p]
            if zlib.crc32(body) != h[6]:
                raise ValueError('bad checksum in frame %s' % (key,))
            save('{}/bop/{}/{}/{}'.format(out, key[0], part[2], os.path.basename(part[3])), body)
    save(done, b'')


def key_frames(out):
    url = resolved('ycbv_test_all.zip')
    z = remote_zip(url)
    for name in z.namelist():
        if name.endswith('scene_gt.json'):
            save('{}/bop/{}/scene_gt.json'.format(out, name.split('/')[-2]), z.read(name))
    models = remote_zip(resolved('ycbv_models.zip'))
    for name in models.namelist():
        if name.startswith('models_eval/') and name.endswith('.ply'):
            save('{}/bop/models_eval/{}'.format(out, os.path.basename(name)), models.read(name))
    ranges = frame_ranges(z)
    with open(out + '/raw/ycb_data/image_sets/keyframe.txt') as f:
        keys = [('%06d' % int(line.split('/')[0]), line.strip().split('/')[1]) for line in f]
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(store_frame, out, url, key, *ranges[key]) for key in keys]
        for job in jobs:
            job.result()
    print('key frames:', len(keys))


def main():
    out = os.path.abspath(sys.argv[1])
    weights(out)
    original_annotations(out)
    training_truth(out)
    key_frames(out)


if __name__ == '__main__':
    main()
