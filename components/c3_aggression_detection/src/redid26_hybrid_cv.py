"""Offline paired Re-DID hybrid ridge study. No deployment changes."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from src import redid26_matched_cv as matched


def transform(x, mean, scale):
    return F.normalize(((x.double() - mean) / scale).clamp(-5, 5), dim=1)


def gram(x, z):
    linear = x @ z.T
    return .5 * (linear + torch.exp(linear - 1))


class Head(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        for key in ('mean', 'scale', 'z', 'alpha'):
            self.register_buffer(key, state[key])

    def forward(self, x):
        return 4 * (gram(transform(x, self.mean, self.scale), self.z) @ self.alpha)


def fit_chunks(chunks):
    n = [sum(c == i for c, _ in chunks) for i in (0, 1)]
    if not all(n):
        raise ValueError('Missing training class')
    x = torch.cat([v for _, v in chunks]).double()
    w = torch.cat([x.new_full((len(v),), .5 / (len(v) * n[c])) for c, v in chunks])
    y = torch.cat([x.new_full((len(v),), 2*c-1) for c, v in chunks])
    mean = w @ x
    scale = (w @ (x - mean).square()).sqrt().clamp_min(.01)
    z = transform(x, mean, scale)
    alpha = torch.linalg.solve(gram(z, z) + torch.diag(.001 / w), y)
    if not torch.isfinite(alpha).all():
        raise ValueError('Invalid fit')
    return Head(dict(mean=mean, scale=scale, z=z, alpha=alpha)).eval()


class Experiment(matched.Experiment):
    schema = 'redid26_hybrid_ridge_v1'

    @classmethod
    def fit(cls, fit, directory, receipt, loader):
        chunks, counts = cls.collect(fit, directory, receipt, loader)
        return fit_chunks(chunks), counts

    restore = Head

    @classmethod
    def predict(cls, cache, keys, model):
        if set(keys).intersection(model['keys']):
            raise ValueError('Training overlap')
        head = cls.restore(model).eval()
        contexts, labels, scores = [], {}, []
        for key in keys:
            context, indices, x, label = cache[key]
            contexts.append(context)
            labels[key] = label
            row = [None] * len(context['records'])
            for i, value in zip(indices, head(x).sigmoid().tolist(), strict=True):
                row[i] = value
            scores.append(row)
        return (contexts, labels), scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=matched.base.ROOT/'hybrid_cv')
    torch.set_num_threads(4)
    matched.run(parser.parse_args().out, Experiment(), 'Hybrid')
