"""Masked, past-only directed response-change forecasting, with symmetric readout.

The operator is a research hypothesis, not a demonstrated novelty/performance claim.
No normalization layer aggregates over time. Attention is diagnostic, not attribution.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import VARIANTS

REGIONS = ((0, 1, 2, 3, 4), (5, 6, 11, 12), (5, 7, 9),
           (6, 8, 10), (11, 13, 15), (12, 14, 16))
SPEECH_DIM = 780  # frozen XLM-R mean embedding (768) + past acoustic features (12)


def masked_mean(x, mask, dim):
    weight = mask.to(x.dtype)
    while weight.ndim < x.ndim:
        weight = weight.unsqueeze(-1)
    return torch.where(weight > 0, x * weight, 0.).sum(dim) / weight.sum(dim).clamp_min(1e-8)


def normalize_pose(sk, mask, times):
    clean = torch.where(mask[..., None], sk, 0.)
    if not torch.isfinite(clean).all():
        raise ValueError('Nonfinite observed joints')
    xy = clean[..., :2]
    center = masked_mean(xy, mask, 2)
    hip = masked_mean(xy[:, :, 11:13], mask[:, :, 11:13], 2)
    center = torch.where(mask[:, :, 11:13].any(2)[..., None], hip, center)
    hi = xy.masked_fill(~mask[..., None], -1e4).amax(2)
    lo = xy.masked_fill(~mask[..., None], 1e4).amin(2)
    scale = (hi - lo).amax(-1).clamp_min(.02)
    scale = torch.where(mask.any(2), scale, 1.)
    relative = ((xy - center[:, :, None]) / scale[:, :, None, :, None]).clamp(-5, 5)
    nodes = torch.cat((relative, clean[..., 2:3].clamp(0, 1)), -1)
    nodes = torch.where(mask[..., None], nodes, 0.)
    velocity = torch.zeros_like(center)
    dt = times[:, 1:] - times[:, :-1]
    valid = mask.any(2)
    consecutive = valid[:, 1:] & valid[:, :-1] & (dt > 0)[..., None] & (dt <= .35)[..., None]
    velocity[:, 1:] = torch.where(consecutive[..., None],
        (center[:, 1:] - center[:, :-1]) / dt.clamp_min(1e-4)[..., None, None], 0.).clamp(-10, 10)
    return nodes, center, velocity, scale


class CausalGraphBlock(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        from c3_model import build_adj
        self.register_buffer('adjacency', torch.tensor(build_adj(M=1)))
        self.project = nn.Linear(incoming, outgoing)
        self.temporal = nn.Conv1d(outgoing, outgoing, 3)
        self.residual = nn.Linear(incoming, outgoing)
        self.norm = nn.LayerNorm(outgoing)

    def forward(self, x, valid):  # B,T,V,P,C
        b, t, v, p, _ = x.shape
        projected = torch.where(valid[..., None], self.project(x), 0.)
        graph = torch.einsum('btvpc,vw->btwpc', projected, self.adjacency)
        graph = torch.where(valid[..., None], graph, 0.)
        sequence = graph.permute(0, 2, 3, 4, 1).reshape(b*v*p, -1, t)
        sequence = self.temporal(F.pad(sequence, (2, 0)))
        sequence = sequence.reshape(b, v, p, -1, t).permute(0, 4, 1, 2, 3)
        result = F.gelu(self.norm(sequence + self.residual(x)))
        return torch.where(valid[..., None], result, 0.)


class ResponseChange(nn.Module):
    def __init__(self, simultaneous=False, change=True):
        super().__init__()
        self.delays = (0.,) if simultaneous else (0., .2, .6, 1.)
        self.change = change
        self.project = nn.Linear(64, 32)
        self.relation = nn.Sequential(nn.Linear(102, 32), nn.GELU(), nn.Linear(32, 16))
        self.attention = nn.Linear(32, 1)

    def forward(self, encoded, nodes, mask, times, tm, centers, velocity, scales):
        body = torch.stack([masked_mean(encoded[:, :, list(j)], mask[:, :, list(j)], 2)
                            for j in REGIONS], 2)
        confidence = torch.stack([masked_mean(nodes[:, :, list(j), :, 2], mask[:, :, list(j)], 2)
                                  for j in REGIONS], 2)
        visible = torch.stack([mask[:, :, list(j)].any(2) for j in REGIONS], 2)
        body = self.project(body)
        safe_times = torch.where(tm, times, -1e6)
        cutoff = safe_times.amax(1)
        age = cutoff[:, None] - safe_times
        recent = tm & (age >= 0) & (age <= 1. + 1e-7)
        reference = tm & (age >= 2. - 1e-7) & (age <= 4. + 1e-7)
        directions, weights, availability = [], [], []
        for source, target in ((0, 1), (1, 0)):
            descriptors, valid_edges, changed_edges = [], [], []
            for delay in self.delays:
                desired = safe_times - delay
                ix = torch.searchsorted(safe_times.contiguous(), desired.contiguous(), right=True) - 1
                ix = ix.clamp_min(0)
                batch = torch.arange(len(body), device=body.device)[:, None]
                selected_time = safe_times[batch, ix]
                # No nearest/future frame, even for nonuniform sampling.
                aligned = tm & tm[batch, ix] & (selected_time <= desired) & (desired-selected_time <= .09)
                earlier = body[batch, ix, :, source]
                later = body[:, :, :, target]
                a = earlier[:, :, :, None].expand(-1, -1, -1, 6, -1)
                z = later[:, :, None].expand(-1, -1, 6, -1, -1)
                scale = ((scales[batch, ix, source] + scales[:, :, target]) / 2).clamp_min(.02)
                relative = (centers[:, :, target] - centers[batch, ix, source]) / scale[..., None]
                motion = (velocity[:, :, target] - velocity[batch, ix, source]) / scale[..., None]
                geometry = torch.cat((relative, motion), -1).clamp(-10, 10)
                geometry = geometry[:, :, None, None].expand(-1, -1, 6, 6, -1)
                ca = confidence[batch, ix, :, source][:, :, :, None].expand(-1, -1, -1, 6)
                cb = confidence[:, :, :, target][:, :, None].expand(-1, -1, 6, -1)
                edge = (visible[batch, ix, :, source][:, :, :, None] &
                        visible[:, :, :, target][:, :, None] & aligned[:, :, None, None])
                r = self.relation(torch.cat((a, z, z-a, geometry, ca[..., None], cb[..., None]), -1))
                quality = ca * cb * edge
                first = masked_mean(r, quality * recent[:, :, None, None], 1)
                old = masked_mean(r, quality * reference[:, :, None, None], 1)
                have_recent = (edge & recent[:, :, None, None]).any(1)
                have_reference = (edge & reference[:, :, None, None]).any(1)
                changed = have_recent & have_reference
                delta = torch.where(changed[..., None], first-old, 0.) if self.change else torch.zeros_like(first)
                descriptors.append(torch.cat((first, delta), -1).flatten(1, 2))
                valid_edges.append(have_recent.flatten(1))
                changed_edges.append(changed.flatten(1))
            values = torch.cat(descriptors, 1)
            known = torch.cat(valid_edges, 1)
            logits = self.attention(values).squeeze(-1).masked_fill(~known, -1e4)
            attention = logits.softmax(1) * known
            attention = attention / attention.sum(1, keepdim=True).clamp_min(1e-8)
            directions.append((values * attention[..., None]).sum(1))
            weights.append(attention)
            availability.append(torch.cat(changed_edges, 1).any(1))
        a, b = directions
        return torch.cat(((a+b)/2, (a-b).abs()), -1), torch.stack(availability).any(0), torch.stack(weights, 1)


class ResponseForecastNet(nn.Module):
    def __init__(self, variant='full', dropout=.2):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError('Unknown RCF variant')
        self.variant = variant
        self.blocks = nn.ModuleList((CausalGraphBlock(3, 32), CausalGraphBlock(32, 64)))
        self.response = ResponseChange(variant == 'simultaneous', variant != 'no_change')
        self.pose_projection = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Dropout(dropout))
        self.speech_projection = nn.Sequential(nn.Linear(SPEECH_DIM, 32), nn.GELU(), nn.Dropout(dropout))
        self.register_buffer('speech_mean', torch.zeros(SPEECH_DIM))
        self.register_buffer('speech_scale', torch.ones(SPEECH_DIM))
        self.forecast = nn.Sequential(nn.Linear(161, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 4))
        self.physical = nn.Linear(128, 1)
        self.verbal = nn.Linear(32, 1)
        if variant == 'temporal':
            self.temporal_control = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 64))
            self.response.requires_grad_(False)
        if variant == 'stgcn':
            from src.stgcn_baseline import JointOnlySTGCN
            self.reference = JointOnlySTGCN()
            self.reference_projection = nn.Linear(64, 128)
            self.reference.heads.requires_grad_(False)
            self.blocks.requires_grad_(False)
            self.response.requires_grad_(False)
            self.pose_projection.requires_grad_(False)

    def forward(self, sk, temporal_mask, observed_mask, frame_times, speech=None, speech_available=None):
        if sk.ndim != 5 or sk.shape[2:] != (17, 2, 3) or sk.shape[1] < 2:
            raise ValueError('Expected skeleton[B,T,17,2,3], T >= 2')
        if temporal_mask.shape != sk.shape[:2] or observed_mask.shape != sk.shape[:-1] or frame_times.shape != sk.shape[:2]:
            raise ValueError('Pose/time/mask shapes differ')
        if not torch.isfinite(frame_times[temporal_mask]).all():
            raise ValueError('Nonfinite observed timestamps')
        if (temporal_mask[:, :-1] & ~temporal_mask[:, 1:]).any():
            raise ValueError('Temporal masks must be trailing windows with leading padding only')
        frame_times = torch.where(temporal_mask, frame_times, -1.)
        adjacent = temporal_mask[:, 1:] & temporal_mask[:, :-1]
        dt = frame_times[:, 1:] - frame_times[:, :-1]
        if (dt[adjacent] <= 0).any():
            raise ValueError('Observed timestamps must increase')
        mask = observed_mask & temporal_mask[:, :, None, None]
        nodes, centers, velocity, scales = normalize_pose(sk, mask, frame_times)
        encoded = nodes
        for block in self.blocks:
            encoded = block(encoded, mask)
        per_person = masked_mean(masked_mean(encoded, mask, 2), mask.any(2), 1)
        pooled = torch.cat((per_person.mean(1), (per_person[:, 0]-per_person[:, 1]).abs()), -1)
        if self.variant in ('temporal', 'stgcn'):
            relation = self.temporal_control(pooled) if self.variant == 'temporal' else sk.new_zeros((len(sk), 64))
            response_available = torch.zeros(len(sk), dtype=torch.bool, device=sk.device)
            attention = sk.new_zeros((len(sk), 2, 0))
        else:
            relation, response_available, attention = self.response(encoded, nodes, mask, frame_times,
                                                                   temporal_mask, centers, velocity, scales)
        pose = self.pose_projection(torch.cat((pooled, relation), -1))
        if self.variant == 'stgcn':
            vectors = []
            for i in range(len(sk)):
                x = torch.where(mask[i, temporal_mask[i]][..., None], sk[i, temporal_mask[i]], 0.)
                if len(x):
                    x = x.permute(3, 0, 2, 1).reshape(1, 3, len(x), 34)
                    vectors.append(self.reference.encoder(x)[0])
                else:
                    vectors.append(sk.new_zeros(64))
            pose = self.reference_projection(torch.stack(vectors))
        b = len(sk)
        speech = sk.new_zeros((b, SPEECH_DIM)) if speech is None else speech
        available = torch.zeros(b, dtype=torch.bool, device=sk.device) if speech_available is None else speech_available.bool()
        if speech.shape != (b, SPEECH_DIM) or available.shape != (b,):
            raise ValueError('Speech feature/availability shape mismatch')
        speech = torch.where(available[:, None], speech, 0.)
        if not torch.isfinite(speech).all():
            raise ValueError('Nonfinite available speech')
        normal = ((speech-self.speech_mean)/self.speech_scale.clamp_min(.01)).clamp(-10, 10)
        voice = self.speech_projection(normal) * available[:, None]
        use_audio = available if self.variant == 'full' else torch.zeros_like(available)
        joint = torch.cat((pose, voice*use_audio[:, None], use_audio[:, None].to(sk.dtype)), -1)
        logits = self.forecast(joint)
        current = mask[:, -1].sum(1).amin(-1) >= 6
        valid = (temporal_mask.sum(1) >= 8) & current
        return dict(forecast_logits=logits, risk_scores=logits.softmax(-1)[:, 1:].cumsum(-1),
                    physical_logit=self.physical(pose).squeeze(-1), verbal_logit=self.verbal(voice).squeeze(-1),
                    embedding=F.normalize(pose, dim=-1), valid_pose=valid,
                    verbal_available=available, response_available=response_available,
                    attention=attention.detach())


def supervised_contrastive(embedding, labels, known, nuisance, controls=None, margin=.2):
    """Fit-batch positives and non-escalating negatives matched on distance/motion/quality."""
    losses = []
    controls = torch.zeros_like(known) if controls is None else controls.bool()
    scale = nuisance[known].std(0, unbiased=False).clamp_min(.001) if known.any() else torch.ones_like(nuisance[0])
    for i in torch.where(known & (labels > 0))[0]:
        positive = torch.where(known & (labels > 0) & (torch.arange(len(labels), device=labels.device) != i))[0]
        negative = torch.where(known & (labels == 0) & controls)[0]
        if not len(positive) or not len(negative):
            continue
        closest = negative[((nuisance[negative]-nuisance[i])/scale).square().sum(-1).argmin()]
        pos_distance = (1 - embedding[i] @ embedding[positive].T).mean()
        neg_distance = 1 - embedding[i] @ embedding[closest]
        losses.append(F.relu(pos_distance-neg_distance+margin))
    return torch.stack(losses).mean() if losses else embedding.sum()*0.


def research_loss(output, batch):
    terms = {}
    known = batch['target_mask'].bool()
    masks = (known[:, 0] & output['valid_pose'], known[:, 1] & output['valid_pose'],
             known[:, 2] & output['verbal_available'])
    zero = output['forecast_logits'].sum()*0.
    terms['forecast'] = F.cross_entropy(output['forecast_logits'][masks[0]], batch['targets'][masks[0], 0].long()) if masks[0].any() else zero
    for name, col, logit in (('physical', 1, 'physical_logit'), ('verbal', 2, 'verbal_logit')):
        valid = masks[col]
        terms[name] = F.binary_cross_entropy_with_logits(output[logit][valid], batch['targets'][valid, col].float()) if valid.any() else zero
    terms['contrastive'] = supervised_contrastive(output['embedding'], batch['targets'][:, 0], masks[0], batch['nuisance'],
                                                batch.get('contrastive_control'))
    terms['total'] = terms['forecast'] + .3*terms['physical'] + .3*terms['verbal'] + .1*terms['contrastive']
    return terms
