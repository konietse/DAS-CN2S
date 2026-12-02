import copy
import math
import multiprocessing as mp
import pickle

import numpy as np

import torch
import torch.nn.functional as F

from tqdm import tqdm

from masks import xmask, get_offsets
from models import CN2SUNet


# time window of the patch that the masked center depends on, found by propagating NaNs
# the U-Net is translation equivariant on a grid of 2**n_layers samples, so cropping to it is exact
def _input_window(model, input_mask, rows, cols):
    nt = input_mask.shape[-1]
    align = 2 ** len(model.downs) if isinstance(model, CN2SUNet) else nt
    if model.training or nt % align != 0:
        return 0, nt

    def independent(t0, t1):
        x = input_mask.clone()
        x[..., :t0] = float('nan')
        x[..., t1:] = float('nan')
        return not torch.isnan(model(x)[..., rows[0]:rows[1], cols[0]:cols[1]]).any()

    # binary search for the largest t0 and the smallest t1 on the grid
    lo, hi = 0, cols[0] // align
    while lo < hi:
        k = (lo + hi + 1) // 2
        lo, hi = (k, hi) if independent(k * align, nt) else (lo, k - 1)
    t0 = lo * align
    lo, hi = math.ceil((cols[1] - t0) / align), (nt - t0) // align
    while lo < hi:
        k = (lo + hi) // 2
        lo, hi = (lo, k) if independent(t0, t0 + k * align) else (k + 1, hi)
    return t0, t0 + lo * align


# sums the center predictions of the patches i0 <= i < i1, j0 <= j < j1
def _reconstruct_block(model, data_pad, i0, i1, j0, j1, g):
    nx, sx, st = g['nx'], g['nx_stride'], g['nt_stride']
    (r0, r1), (c0, c1), (t0, t1) = g['rows'], g['cols'], g['window']
    input_mask, center = g['input_mask'], g['center']
    device = input_mask.device

    x0, y0 = i0 * sx + r0, j0 * st + c0
    shape = ((i1 - 1 - i0) * sx + r1 - r0, (j1 - 1 - j0) * st + c1 - c0)
    result = torch.zeros(shape, dtype=data_pad.dtype, device=device)
    freq = torch.zeros_like(result)
    positions = [(i * sx, j * st) for i in range(i0, i1) for j in range(j0, j1)]
    for b in range(0, len(positions), g['batch_size']):
        batch = positions[b:b + g['batch_size']]
        x = torch.stack([data_pad[p1:p1 + nx, p2 + t0:p2 + t1] for p1, p2 in batch]).unsqueeze(1).to(device).float()
        x = x * input_mask
        if g['channels_last']:
            x = x.contiguous(memory_format=torch.channels_last)
        # only the masked center of each output is used
        out = model(x)[:, 0, r0:r1, c0 - t0:c1 - t0] * center
        for k, (p1, p2) in enumerate(batch):
            result[p1 + r0 - x0:p1 + r1 - x0, p2 + c0 - y0:p2 + c1 - y0] += out[k]
            freq[p1 + r0 - x0:p1 + r1 - x0, p2 + c0 - y0:p2 + c1 - y0] += center
    return x0, y0, result, freq


_worker = {}


def _init_worker(state, threads):
    # model as bytes and data block by block, no shared memory
    torch.set_num_threads(threads)
    model, g = pickle.loads(state)
    _worker.update(model=model.to(memory_format=torch.channels_last), g=g)


@torch.no_grad()
def _run_worker(task):
    (i0, i1, j0, j1), block = task
    g = _worker['g']
    x0, y0, result, freq = _reconstruct_block(_worker['model'], torch.from_numpy(block), 0, i1 - i0, 0, j1 - j0, g)
    return x0 + i0 * g['nx_stride'], y0 + j0 * g['nt_stride'], result.numpy(), freq.numpy()


@torch.no_grad()
def xreconstruct(model, data, nx, nt, nx_width, nx_stride=None, nt_stride=None, batch_size=128, dx=4, fs=50, ende=False,
                 verbose=True, num_workers=0, threads_per_worker=1):
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device('cpu')

    off1, off2, toff1, toff2 = get_offsets(nx_width, dx=dx, fs=fs)
    nt_width = toff1 + toff2 + 1 # int(np.round((nx_width-1)/m_l))
    if nx_stride is None:
        nx_stride = nx_width // 2
    if nt_stride is None:
        nt_stride = nt_width // 2
    NX, NT = data.shape

    lower_res = max(nx//2 - off1, 0)
    upper_res = nx-1 - min(nx//2 + off2, nx-1)
    left_res = max(nt//2 - toff1, 0)
    right_res = nt-1 - min(nt//2 + toff2, nt-1)
    if ende:
        left_res = 0
        right_res = 0
        nt_width = nt

    # pad wrt. the window size and stride
    NX_pad = (NX // nx_stride) * nx_stride + nx_width - NX
    NT_pad = (NT // nt_stride) * nt_stride + nt_width - NT
    data_pad = F.pad(data, (left_res, right_res + NT_pad, lower_res, upper_res + NX_pad), mode='constant')

    result = torch.zeros_like(data_pad).to(device)
    freq = torch.zeros_like(data_pad).to(device)

    input_mask, center_mask = xmask(torch.randn(1,1,nx,nt).to(device), torch.tensor([[nx//2,nt//2]]), nx_width=nx_width, dx=dx, fs=fs)
    if ende:
        center_mask = torch.ones_like(center_mask) * (torch.sum(center_mask, dim=-1, keepdim=True) > 0)
        input_mask = 1 - center_mask

    # bounding box of the center and the input window it depends on
    rows = torch.nonzero(center_mask[0, 0].sum(1)).flatten()
    cols = torch.nonzero(center_mask[0, 0].sum(0)).flatten()
    rows, cols = (rows[0].item(), rows[-1].item() + 1), (cols[0].item(), cols[-1].item() + 1)
    t0, t1 = _input_window(model, input_mask, rows, cols)

    num_patches_x = (NX + NX_pad - nx_width) // nx_stride + 1
    num_patches_t = (NT + NT_pad - nt_width) // nt_stride + 1
    g = dict(nx=nx, nx_stride=nx_stride, nt_stride=nt_stride, num_patches_t=num_patches_t, batch_size=batch_size,
             rows=rows, cols=cols, window=(t0, t1), input_mask=input_mask[..., t0:t1],
             center=center_mask[0, 0, rows[0]:rows[1], cols[0]:cols[1]], channels_last=device.type == 'cpu')

    if device.type == 'cpu' and num_workers > 0:
        # small tasks keep all workers busy
        n = 32
        chunks = [(i, i + 1, j, min(j + n, num_patches_t)) for i in range(num_patches_x) for j in range(0, num_patches_t, n)]
        tasks = (((i0, i1, j0, j1), data_pad[i0 * nx_stride:(i1 - 1) * nx_stride + nx,
                                              j0 * nt_stride:(j1 - 1) * nt_stride + nt].numpy())
                 for i0, i1, j0, j1 in chunks)
        # spawn, OpenMP deadlocks after fork (scripts need a __main__ guard)
        pool = mp.get_context('spawn').Pool(num_workers, initializer=_init_worker,
                                            initargs=(pickle.dumps((model, g)), threads_per_worker))
        parts = pool.imap_unordered(_run_worker, tasks)
    else:
        if device.type == 'cpu':
            model = copy.deepcopy(model).to(memory_format=torch.channels_last)
        # several rows per chunk, few partial batches
        n = math.ceil(16 * batch_size / num_patches_t)
        chunks = [(i, min(i + n, num_patches_x), 0, num_patches_t) for i in range(0, num_patches_x, n)]
        pool = None
        parts = (_reconstruct_block(model, data_pad, *chunk, g) for chunk in chunks)

    try:
        for x0, y0, part, part_freq in tqdm(parts, total=len(chunks), disable=not verbose):
            h, w = part.shape
            result[x0:x0 + h, y0:y0 + w] += torch.as_tensor(part, device=device)
            freq[x0:x0 + h, y0:y0 + w] += torch.as_tensor(part_freq, device=device)
    finally:
        if pool is not None:
            pool.terminate()

    # remove padding
    result = result[lower_res:lower_res+NX, left_res:left_res+NT]
    freq = freq[lower_res:lower_res+NX, left_res:left_res+NT]
    return result / freq

@torch.no_grad()
def channelwise_reconstruct(model, data, nx, nt, batch_size=256):
    datas = data.split(batch_size, dim=0)
    recs = []
    for data in datas:
        recs.append(channelwise_reconstruct_part(model, data, nx, nt))
    return torch.cat(recs, dim=0)

@torch.no_grad()
def channelwise_reconstruct_part(model, data, nx, nt):

    try:
        device = next(model.parameters()).device
    except:
        device = torch.device('cpu')

    NX, NT = data.shape
    stride = 2048

    NT_pad = (NT // stride) * stride + stride - NT
    num_patches_t = (NT - 2048) // stride + 1
    rec = torch.zeros((NX, NT))
    freq = torch.zeros((NX, NT))
    
    lower_res = int(np.floor(nx/2))
    upper_res = int(np.ceil(nx/2))
    data_pad = F.pad(data, (0,0,lower_res, upper_res), mode='constant')
    
    masks = torch.ones((NX, 1, nx, nt)).to(device)
    masks[:,:,nx//2] = 0
    for i in range(num_patches_t):    
        noisy_samples = torch.zeros((NX, 1, nx, nt)).to(device)
        for j in range(NX):
            noisy_samples[j] = data_pad[j:j+nx, i*stride:i*stride + nt]
        x = (noisy_samples * masks).float().to(device)
        out = (model(x) * (1 - masks)).detach().cpu()
        rec[:, i*stride:i*stride + nt] += torch.sum(out, axis=(1,2))
        freq[:, i*stride:i*stride + nt] += torch.sum(1 - masks.detach().cpu(), axis=(1,2))

    if NT % stride != 0:
        noisy_samples = torch.zeros((NX, 1, nx, nt)).to(device)
        for j in range(NX):
            noisy_samples[j] = data_pad[j:j+nx, -nt:]
        x = (noisy_samples * masks).float().to(device)
        out = (model(x) * (1 - masks)).detach().cpu()
        rec[:, -nt:] += torch.sum(out, axis=(1,2))
        freq[:, -nt:] += torch.sum(1 - masks.detach().cpu(), axis=(1,2))
        
    rec /= freq    
    return rec