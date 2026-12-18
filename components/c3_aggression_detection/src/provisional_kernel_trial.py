"""Development-only model selection and a single paired research replay."""
from collections import Counter
from pathlib import Path
import argparse

import numpy as np
import torch
from torch import nn
from src import provisional_cpu_trial as trial
from src import provisional_pair_replay as paired
from src import redid_rgb_contact_pilot as p


class Kernel(nn.Module):
    def __init__(self, center, basis, alpha, gamma, fraction):
        super().__init__()
        self.register_buffer('center', center)
        self.register_buffer('basis', basis)
        self.register_buffer('alpha', alpha)
        self.register_buffer('gamma', gamma)
        self.register_buffer('fraction', fraction)
        self.prior = paired.LinearReadout(center.numel())

    def forward(self, x):
        z = nn.functional.normalize(x-self.center)
        k = torch.exp(self.gamma*((z @ self.basis.T).clamp(-1,1)-1))
        return (1-self.fraction)*self.prior(x).reshape(-1) + self.fraction*4*(k @ self.alpha)


class Experiment:
    schema = 'c3_kernel_v4'
    limits = dict(negative_false_alarms=0, off_window_warnings=1)

    @classmethod
    def restore(cls, checkpoint):
        if checkpoint['schema'] != cls.schema:
            raise ValueError('Unexpected model schema')
        return Kernel(*(checkpoint['state'][k] for k in ('center','basis','alpha','gamma','fraction'))).eval()

    @staticmethod
    def fit(contexts, directory, receipt, loader):
        prior = torch.load('outputs/provisional_cpu_trial_v1/experimental_head.pt',
                           weights_only=True, map_location='cpu')
        if prior['fit_ids'] != [c['video_id'] for c in contexts]:
            raise ValueError('Unmatched fitting sources')
        samples = []
        for c in contexts:
            indices, matrix = loader(c, directory, receipt)
            for i, vector in zip(indices, matrix, strict=True):
                y = c['records'][i]['train_target']
                if y in (0,1):
                    samples.append((c['group'], y, vector))
        x = torch.from_numpy(np.stack([v for _,_,v in samples])).float()
        center = x.mean(0)
        z = nn.functional.normalize(x-center)
        strata = Counter((g,y) for g,y,_ in samples)
        classes = Counter(y for _,y in strata)
        w = torch.tensor([len(samples)/2/classes[y]/strata[g,y] for g,y,_ in samples])
        target = torch.tensor([2.*y-1 for _,y,_ in samples])
        candidates = []
        for gamma in (.25, 1., 4.):
            gram = torch.exp(gamma*((z @ z.T).clamp(-1,1)-1))
            for penalty in (.1, 1.):
                alpha = torch.linalg.solve(gram + torch.diag(penalty/w), target)
                for mix in (1., .75, .5, .25):
                    head = Kernel(center,z,alpha,torch.tensor(gamma),torch.tensor(mix))
                    head.prior.load_state_dict(prior['state'])
                    candidates.append((head.eval(),dict(gamma=gamma, penalty=penalty, mix=mix)))
        return candidates, dict(positive=int((target>0).sum()), negative=int((target<0).sum()))

    @classmethod
    def select(cls, candidates, dev, labels, threshold, loader, receipt):
        cache = {c['video_id']:loader(c,p.EMBEDDINGS,receipt) for c in dev}
        records = []
        for head, config in candidates:
            scores = p.forecasts(dev,head,p.EMBEDDINGS,receipt,
                                 feature_loader=lambda c,d,r:cache[c['video_id']])
            choice, _ = p.threshold_on_dev(dev,scores,labels,threshold,limits=cls.limits)
            first = p.first_warning_audit(choice[4])
            error = sum(abs(s['first_lead_s']-2) if s['timely'] else 0 for s in first['sources'])
            records.append(dict(**config, timely=choice[0], false=-choice[1],
                                outside=-choice[2], error=error))
        best = max(range(len(records)),key=lambda i:(records[i]['timely'],-records[i]['false'],
                   -records[i]['outside'],-records[i]['error']))
        return candidates[best][0], dict(selected=best, trials=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat',action='store_true')
    version = 'v4_repeat' if parser.parse_args().repeat else 'v4'
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = Path('outputs/provisional_cpu_trial_'+version)
    if out.exists():
        raise FileExistsError(out)
    p.run(out,True,augment=trial.augment,experiment=Experiment)
    paired.run(out/'paired.json',Path('outputs/fresh_proxy_trial_v2'),version,Experiment.restore)
