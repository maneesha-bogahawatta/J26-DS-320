"""Small causal recurrent predictor over frozen video embeddings.

Future features are training targets only. No online input accesses them.
"""

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


def fit_projection(values, dimensions=32):
    tensor = torch.from_numpy(values)
    mean = tensor.mean(0)
    scale = tensor.std(0, correction=0).clamp_min(.01)
    standardized = ((tensor-mean)/scale).clamp(-5., 5.)
    if dimensions is None:
        return dict(mean=mean, scale=scale, basis=None, latent_scale=None, explained_variance=1.)
    _, singular, basis = torch.linalg.svd(standardized, full_matrices=False)
    basis = basis[:dimensions].T.contiguous()
    latent_scale = (standardized@basis).std(0, correction=0).clamp_min(.1)
    return dict(mean=mean, scale=scale, basis=basis, latent_scale=latent_scale,
        explained_variance=float(singular[:dimensions].square().sum()/singular.square().sum()))


def project(values, state):
    x = torch.from_numpy(values)
    standardized = ((x-state['mean'])/state['scale']).clamp(-5., 5.)
    if state['basis'] is None:
        return standardized.numpy()
    return ((standardized@state['basis'])/state['latent_scale']).clamp(-5., 5.).numpy()


def histories(records, indices, latent, max_steps=11, span_s=4., max_gap_s=1.):
    """Right-pad actual past observations; reset at gaps/scenes, never fill."""
    inputs = np.zeros((len(indices), max_steps, latent.shape[1]+1), np.float32)
    lengths = np.empty(len(indices), np.int64)
    past = []
    last = None
    for position, index in enumerate(indices):
        now = records[int(index)]
        if last is not None:
            gap = now['t_s']-last['t_s']
            if gap <= 0:
                raise ValueError('Causal histories require strictly increasing decision times')
            if gap > max_gap_s+1.e-6 or now['segment_id'] != last['segment_id']:
                past = []
        past.append(position)
        past = [p for p in past if now['t_s']-records[int(indices[p])]['t_s'] <= span_s+1.e-6][-max_steps:]
        n = len(past)
        inputs[position, :n, :-1] = latent[past]
        for step in range(1, n):
            inputs[position, step, -1] = records[int(indices[past[step]])]['t_s']-records[int(indices[past[step-1]])]['t_s']
        lengths[position] = n
        last = now
    return inputs, lengths


def future_targets(records, indices, latent, horizon_s=.8, tolerance_s=.08):
    targets = np.zeros_like(latent)
    valid = np.zeros(len(indices), bool)
    for i, index in enumerate(indices):
        now = records[int(index)]
        candidates = [j for j in range(i+1, len(indices))
            if records[int(indices[j])]['segment_id'] == now['segment_id']
            and abs(records[int(indices[j])]['t_s']-now['t_s']-horizon_s) <= tolerance_s]
        if candidates:
            chosen = min(candidates, key=lambda j: abs(records[int(indices[j])]['t_s']-now['t_s']-horizon_s))
            targets[i], valid[i] = latent[chosen], True
    return targets, valid


class CausalLatentGRU(nn.Module):
    def __init__(self, dimensions=32, hidden=32):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(dimensions+1, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.future = nn.Linear(hidden, dimensions)
        self.risk = nn.Linear(hidden+dimensions, 1)

    def forward(self, inputs, lengths):
        packed = pack_padded_sequence(self.input_layer(inputs), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        state = hidden[-1]
        future = self.future(state)
        return self.risk(torch.cat((state, future), dim=1)).squeeze(1), future


def truncate_history(inputs, lengths, generator):
    # Randomly discard older observations independently of class labels.
    keep = (torch.rand(len(lengths), generator=generator)*lengths).long()+1
    positions = torch.arange(inputs.shape[1])[None]+(lengths-keep)[:, None]
    output = inputs.gather(1, positions.clamp_max(inputs.shape[1]-1)[..., None].expand_as(inputs))
    output = output*(torch.arange(inputs.shape[1])[None, :, None] < keep[:, None, None])
    output[:, 0, -1] = 0.
    return output, keep
