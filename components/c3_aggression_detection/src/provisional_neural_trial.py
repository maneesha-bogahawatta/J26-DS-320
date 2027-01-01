"""Offline CPU experiment with a fixed, training-only neural ensemble."""
from collections import Counter
from pathlib import Path
import argparse

import numpy as np
import torch
from torch import nn

from src import provisional_cpu_trial as trial
from src import provisional_pair_replay as paired


class Ensemble(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('projection', torch.zeros(width, rank))
        self.members = nn.ModuleList([
            nn.Sequential(nn.Linear(rank, 48), nn.GELU(), nn.Dropout(.35), nn.Linear(48, 1))
            for _ in range(7)])

    def forward(self, x):
        z = (x - self.center) @ self.projection
        return torch.stack([net(z).squeeze(-1) for net in self.members]).mean(0)


class Experiment:
    schema = 'c3_provisional_mlp_v3'
    limits = dict(negative_false_alarms=0, off_window_warnings=1)

    @classmethod
    def restore(cls, checkpoint):
        if checkpoint['schema'] != cls.schema:
            raise ValueError('Unexpected model schema')
        return Ensemble(*checkpoint['state']['projection'].shape).eval()

    @staticmethod
    def fit(contexts, directory, receipt, loader):
        samples = []
        for c in contexts:
            indices, matrix = loader(c, directory, receipt)
            for i, vector in zip(indices, matrix, strict=True):
                label = c['records'][i]['train_target']
                if label in (0, 1):
                    samples.append((c['group'], label, vector))
        counts = Counter(y for _, y, _ in samples)
        if counts != {0:769, 1:79}:
            raise ValueError('Training sample counts differ from V1')
        x = torch.from_numpy(np.stack([v for _, _, v in samples])).float()
        y = torch.tensor([y for _, y, _ in samples], dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite input')
        model = Ensemble(x.size(1), 128)
        model.center.copy_(x.mean(0))
        centered = x - model.center
        _, s, v = torch.pca_lowrank(centered, q=144, center=False, niter=3)
        model.projection.copy_(v[:, :128] * (len(x)**.5 / s[:128].clamp_min(.01)))
        features = centered @ model.projection
        strata = Counter((g, label) for g, label, _ in samples)
        groups = sorted({g for g, _ in strata})
        for i, net in enumerate(model.members):
            torch.manual_seed(4200+i)
            bag = dict(zip(groups, torch.empty(len(groups)).exponential_().tolist()))
            w = torch.tensor([bag[g]/strata[g,label] for g,label,_ in samples])
            for label in (0, 1):
                w[y == label] *= .5 / w[y == label].sum()
            optimizer = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.04)
            for _ in range(50):
                optimizer.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(features).flatten(), y, weight=w, reduction='sum')
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
        return model.eval(), dict(positive=counts[1], negative=counts[0])


def run(version):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = Path('outputs/provisional_cpu_trial_' + version)
    if out.exists():
        raise FileExistsError(out)
    trial.p.run(out, True, augment=trial.augment, experiment=Experiment)
    paired.run(out/'paired.json', Path('outputs/fresh_proxy_trial_v2'), version, Experiment.restore)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=('v3', 'v3_repeat'), default='v3')
    run(parser.parse_args().version)
