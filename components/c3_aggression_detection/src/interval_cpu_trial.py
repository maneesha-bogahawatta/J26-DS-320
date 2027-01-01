"""Exploratory time-series transfer trial on the frozen V1 research cohort."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from src import provisional_cpu_trial as trial
from src import provisional_pair_replay as paired

p = trial.p


@lru_cache(maxsize=1)
def bank(width):
    rng = np.random.default_rng(20261213)
    projection = rng.standard_normal((width, 256)).astype(np.float32)/np.sqrt(float(width))
    kernels = rng.standard_normal((3, 256)).astype(np.float32)
    kernels -= kernels.mean(axis=0)
    return projection.astype(np.float32), kernels


def blocks(context, indices, matrix):
    width = (matrix.shape[1]-1)//2
    proj, kernel = bank(width)
    z = torch.from_numpy(matrix[:, :width]).matmul(torch.from_numpy(proj)).numpy()
    rows = [context['records'][i] for i in indices]
    t = np.array([r['t_s'] for r in rows])
    segment = np.array([r['segment_id'] for r in rows])
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid time order')
    breaks = (np.diff(t)>.65) | (segment[1:]!=segment[:-1])
    starts = np.maximum.accumulate(np.where(np.r_[True,breaks],np.arange(len(t)),0))
    def lag(x,k):
        return x[np.maximum(starts,np.arange(len(t))-k)]
    conv = sum(lag(z,k)*kernel[k] for k in range(3))
    windows = np.stack([lag(z,k) for k in range(5)])
    activations = np.stack([lag(conv,k) for k in range(3)])
    intervals = np.concatenate([z-np.median(windows,axis=0),
                               np.ptp(windows,axis=0)],axis=1)
    pooled = np.concatenate([activations.max(axis=0),activations.min(axis=0),
                             np.abs(activations).mean(axis=0)],axis=1)
    return matrix, intervals, pooled


class Experiment:
    schema = 'c3_interval_research_v5'
    limits = dict(negative_false_alarms=0,off_window_warnings=1)
    modes = ((1,), (2,), (1,2), (0,1), (0,2), (0,1,2))

    def __init__(self):
        self.mode = None

    def transform(self, c, indices, values):
        if self.mode is None or not len(indices):
            return indices,values
        parts = blocks(c,indices,values)
        return indices,np.concatenate([parts[k] for k in self.mode],axis=1)

    def fit(self, fit, directory, receipt, loader):
        models = []
        for self.mode in self.modes:
            torch.manual_seed(42)
            head, counts = p.fitted_head(fit,directory,receipt,feature_loader=loader,
                penalty=1.,rank_weight=.5,pairwise_ranking=True,
                negative_domain_prefix='dancing_', negative_domain_share=.25)
            if counts != {'positive':79,'negative':769}:
                raise ValueError('Unexpected fit cohort')
            models.append(head)
        return models, counts

    def select(self, models, dev, labels, threshold, loader, receipt):
        screen = []
        for self.mode,model in zip(self.modes,models,strict=True):
            scores = p.forecasts(dev,model,p.EMBEDDINGS,receipt,feature_loader=loader)
            choice,_ = p.threshold_on_dev(dev,scores,labels,threshold,limits=self.limits)
            screen.append(dict(parts=self.mode,hits=choice[0],controls=-choice[1],outside=-choice[2]))
        best = max(range(len(screen)),key=lambda i:(screen[i]['hits'],-screen[i]['controls'],
                                                    -screen[i]['outside']))
        self.mode = self.modes[best]
        return models[best],dict(selected=self.mode,results=screen)


def run(version):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    experiment = Experiment()
    root = Path('outputs/provisional_cpu_trial_'+version)
    if root.exists():
        raise FileExistsError(root)
    p.run(root,True,augment=trial.augment,experiment=experiment)
    if paired.read(root/'provisional.json') != paired.read(Path('outputs/provisional_cpu_trial_v1/provisional.json')):
        raise ValueError('V1 labels changed')
    paired.run(root/'paired.json',Path('outputs/fresh_proxy_trial_v2'),version,
               transform=experiment.transform)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat',action='store_true')
    run('v5_repeat' if parser.parse_args().repeat else 'v5')
