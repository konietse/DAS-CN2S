"""Remove traffic noise from a DAS recording (.npy or .h5) with a pretrained CN2S model.
The recording is resampled to 50 Hz, bandpass filtered from 1 to 10 Hz and normalized per channel, e.g.

    python scripts/denoise.py recording.h5 denoised.h5 --transpose --fs 200
"""

import argparse
import sys
import time
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data  # noqa: E402
import inference  # noqa: E402
import models  # noqa: E402

FS = 50
# channel spacing: patch size, masked channels, strides and default checkpoint
GEOMETRY = {
    4: dict(nx=128, nt=512, nx_width=16, stride=(6, 50), ckpt='ckpt/CN2S-finetuned4-complement-128x512-16x180_200.pt'),
    20: dict(nx=32, nt=512, nx_width=4, stride=(2, 50), ckpt='ckpt/CN2S-finetuned20-complement-32x512-4x180_200.pt'),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', type=Path, help='.npy or .h5 file')
    p.add_argument('output', type=Path, help='.npy or .h5 file')
    p.add_argument('--dataset', default='DAS', help='dataset name in the .h5 files')
    p.add_argument('--transpose', action='store_true', help='the input has shape (samples, channels)')
    p.add_argument('--channels', type=int, nargs=2, metavar=('START', 'STOP'), help='only process these channels')
    p.add_argument('--fs', type=float, default=FS, help='sampling rate of the input in Hz')
    p.add_argument('--dx', type=int, choices=sorted(GEOMETRY), default=4, help='channel spacing in m')
    p.add_argument('--ckpt', type=Path, default=None, help='default: the fine-tuned CN2S model for --dx')
    p.add_argument('--no-filter', action='store_true', help='skip the 1 to 10 Hz bandpass filter')
    p.add_argument('--stride', type=int, nargs=2, metavar=('NX', 'NT'), default=None,
                   help='patch stride in channels and samples, larger strides are faster but average fewer '
                        'predictions (default: 6 50 for 4 m and 2 50 for 20 m)')
    p.add_argument('--device', default='cpu', help='cpu or cuda')
    p.add_argument('--workers', type=int, default=None,
                   help='worker processes on the CPU (default: one per physical core, as torch.get_num_threads())')
    p.add_argument('--threads-per-worker', type=int, default=1, help='PyTorch threads per worker process')
    p.add_argument('--batch-size', type=int, default=None, help='patches per forward pass (default: 2 on the CPU, 128 on the GPU)')
    return p.parse_args()


def load(path, dataset, transpose, channels):
    channels = slice(*channels) if channels else slice(None)
    index = (slice(None), channels) if transpose else (channels,)
    if path.suffix == '.npy':
        x = np.load(path, mmap_mode='r')[index]
    else:
        with h5py.File(path, 'r') as hf:
            x = hf[dataset][index]
    x = np.asarray(x, dtype=np.float64)
    return x.T if transpose else x


def save(path, x, dataset, transpose, dx):
    x = x.T if transpose else x
    if path.suffix == '.npy':
        np.save(path, x)
    else:
        with h5py.File(path, 'w') as hf:
            hf.create_dataset(dataset, data=x)
            hf.attrs.update(fs=FS, dx=dx)


def main():
    args = parse_args()
    geo = GEOMETRY[args.dx]
    device = torch.device(args.device)
    if args.workers is None:
        # hyperthreads do not help, the workers are limited by the memory bandwidth
        args.workers = max(1, torch.get_num_threads() // args.threads_per_worker)
    if args.batch_size is None:
        args.batch_size = 2 if device.type == 'cpu' else 128

    x = load(args.input, args.dataset, args.transpose, args.channels)
    print(f'{args.input}: {x.shape[0]} channels, {x.shape[1]} samples at {args.fs:g} Hz')
    if args.fs != FS:
        ratio = Fraction(FS / args.fs).limit_denominator(1000)
        x = signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)
    if not args.no_filter:
        gutter = 1000
        x = data.bandpass(np.pad(x, ((0, 0), (gutter, gutter))), low=1.0, high=10.0, fs=FS, gutter=gutter)
    scale = x.std(axis=-1, keepdims=True)
    scale[scale == 0] = 1

    model = models.CN2SUNet(1, 1, hidden_ch=32, n_layers=4)
    model.load_state_dict(torch.load(args.ckpt or Path(__file__).resolve().parents[1] / geo['ckpt'], map_location='cpu'))
    model.eval().to(device)

    nx_stride, nt_stride = args.stride or geo['stride']
    t = time.time()
    rec = inference.xreconstruct(model, torch.from_numpy((x / scale).astype(np.float32)).to(device), geo['nx'], geo['nt'],
                                 geo['nx_width'], nx_stride=nx_stride, nt_stride=nt_stride, batch_size=args.batch_size,
                                 dx=args.dx, fs=FS, num_workers=args.workers if device.type == 'cpu' else 0,
                                 threads_per_worker=args.threads_per_worker)
    print(f'reconstructed in {time.time() - t:.0f} s')

    save(args.output, rec.cpu().numpy() * scale.astype(np.float32), args.dataset, args.transpose, args.dx)
    print(f'saved {args.output}')


if __name__ == '__main__':
    sys.exit(main())
