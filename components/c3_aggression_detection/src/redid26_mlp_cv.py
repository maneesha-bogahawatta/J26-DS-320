"""Exploratory, offline CPU benchmark on the existing five folds."""
import argparse
from pathlib import Path
import torch
from torch import nn
from src import redid26_hybrid_cv as hybrid

matched = hybrid.matched


class Ensemble(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.models = nn.ModuleList([
            nn.Sequential(nn.Dropout(.35), nn.Linear(mean.numel(), 48),
                          nn.GELU(), nn.Dropout(.4), nn.Linear(48, 1))
            for _ in range(5)])

    def standardize(self, x):
        return ((x.float() - self.mean) / self.scale).clamp(-4, 4)

    def forward(self, x):
        z = self.standardize(x)
        return torch.stack([model(z).flatten() for model in self.models]).mean(0)

    @classmethod
    def restore(cls, state):
        module = cls(state['mean'], state['scale'])
        module.load_state_dict({k:v for k,v in state.items() if k != 'keys'})
        return module.eval()


def fit_chunks(chunks):
    n = [sum(c == i for c, _ in chunks) for i in (0, 1)]
    if not all(n):
        raise ValueError('Missing training class')
    x = torch.cat([v for _,v in chunks]).float()
    y = torch.cat([x.new_full((len(v),), c) for c,v in chunks])
    w = torch.cat([x.new_full((len(v),), .5 / (n[c]*len(v))) for c,v in chunks])
    mean = w @ x
    scale = (w @ (x - mean).square()).sqrt().clamp_min(.01)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1203)
        head = Ensemble(mean, scale)
        z = head.standardize(x)
        for model in head.models:
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
            for _ in range(100):
                idx = torch.multinomial(w, 128, replacement=True)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model(z[idx]).flatten(), y[idx]*.9 + .05)
                opt.zero_grad()
                loss.backward()
                opt.step()
    if not torch.isfinite(head.eval()(x)).all():
        raise ValueError('Non-finite fit')
    return head


class Experiment(hybrid.Experiment):
    schema = 'redid26_mlp_ensemble_v1'
    restore = staticmethod(Ensemble.restore)

    @classmethod
    def fit(cls, fit, directory, receipt, loader):
        chunks, counts = cls.collect(fit, directory, receipt, loader)
        return fit_chunks(chunks), counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=matched.base.ROOT/'mlp_cv')
    torch.set_num_threads(4)
    matched.run(parser.parse_args().out, Experiment(), 'MLP')
