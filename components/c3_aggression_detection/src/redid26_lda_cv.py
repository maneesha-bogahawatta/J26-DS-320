"""Offline source-balanced shrinkage discriminant benchmark."""
import argparse
from pathlib import Path
import torch
from src import redid26_hybrid_cv as hybrid

matched = hybrid.matched


class LinearHead(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        for key in ('direction', 'center'):
            self.register_buffer(key, state[key])

    def forward(self, x):
        return (matched.base.features(x.double()) - self.center) @ self.direction


def fit_chunks(chunks):
    n = [sum(c == i for c, _ in chunks) for i in (0, 1)]
    if min(n) == 0:
        raise ValueError('Missing training class')
    parts = [(c, matched.base.features(v.double())) for c, v in chunks]
    means = [torch.stack([v.mean(0) for c, v in parts if c == i]).mean(0)
             for i in (0, 1)]
    residuals = torch.cat([(v - means[c]) / (2*n[c]*len(v))**.5 for c,v in parts])
    # Equal mixture of pooled covariance and a spherical target, solved in sample space.
    ridge = (residuals.square().sum() / residuals.size(1)).clamp_min(1e-10)
    delta = means[1] - means[0]
    system = residuals @ residuals.T
    system.diagonal().add_(ridge)
    d = delta - residuals.T @ torch.linalg.solve(system, residuals @ delta)
    scale = ((residuals @ d).square().sum() + ridge*d.square().sum()).sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate discriminant')
    return LinearHead(dict(direction=d/scale, center=(means[0]+means[1])/2)).eval()


class Experiment(hybrid.Experiment):
    schema = 'redid26_shrinkage_lda_v1'
    restore = LinearHead

    @classmethod
    def fit(cls, fit, directory, receipt, loader):
        chunks, counts = cls.collect(fit, directory, receipt, loader)
        return fit_chunks(chunks), counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=matched.base.ROOT/'lda_cv')
    torch.set_num_threads(4)
    matched.run(parser.parse_args().out, Experiment(), 'LDA')
