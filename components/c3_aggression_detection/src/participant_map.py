"""Causal motion-map model. Inference has no annotation or source input."""
import torch
from torch import nn
from torch.nn import functional as F


def windows(v,indices):
    if v.ndim!=4 or v.shape[1:]!=(18,32,2) or not torch.isfinite(v).all():
        raise ValueError('Bad flow')
    if len(indices) and (indices.min()<2 or indices.max()>=len(v)):
        raise ValueError('No complete history')
    u=torch.asinh(v.permute(0,3,1,2).float().clamp(-128,128)/12.)
    features=torch.cat([u,u.norm(dim=1,keepdim=True)],dim=1)
    return features[indices[:,None]+torch.arange(-2,1)].reshape(-1,9,18,32)


def network():
    # Every logit sees exactly 12x12 input cells, with stride 2.
    return nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(9,12,3),nn.SiLU(),
                         nn.Conv2d(12,12,3),nn.SiLU(),nn.Conv2d(12,1,2),nn.Flatten())


def coordinates():
    return torch.tensor([(2*x,2*y) for y in range(4) for x in range(11)])


def pool(logits):
    return logits.topk(3,dim=1).values.mean(1)


def mirror(x):
    z=x.flip(-1)
    z[:,::3]*=-1
    return z


def reflect(logits):
    return logits.reshape(-1,4,11).flip(-1).flatten(1)


@torch.no_grad()
def predict(nets,x):
    if len(x)==0:
        return torch.empty(0),torch.empty((0,2),dtype=torch.long)
    logits=torch.stack([.5*(net(x)+reflect(net(mirror(x)))) for net in nets]).mean(0)
    if not torch.isfinite(logits).all():
        raise ValueError('Bad prediction')
    return pool(logits),coordinates()[logits.argmax(1)]
