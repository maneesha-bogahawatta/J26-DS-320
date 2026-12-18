"""Past-window UBI onset readout with the original active-fight head."""

import torch
from torch import nn

from src.kinematic_model import FEATURE_DIM, causal_features
from src.stgcn_baseline import JointOnlySTGCN


class EarlyOnsetC3(nn.Module):
    def __init__(self):
        super().__init__()
        self.baseline = JointOnlySTGCN().requires_grad_(False)
        self.register_buffer('feature_mean', torch.zeros(FEATURE_DIM+1))
        self.register_buffer('feature_scale', torch.ones(FEATURE_DIM+1))
        self.readout = nn.Linear(FEATURE_DIM+1, 1)

    def features(self, sk, temporal_mask, joint_mask, frame_times, baseline_logits):
        motion = causal_features(sk, temporal_mask, joint_mask, frame_times)
        return torch.cat((motion, baseline_logits[:, :1]), dim=1)

    def normalized_features(self, features):
        return ((features-self.feature_mean)/self.feature_scale).clamp(-5., 5.)

    def onset_logit(self, features):
        return self.readout(self.normalized_features(features)).squeeze(1)

    def forward(self, sk, temporal_mask, joint_mask, frame_times):
        baseline = self.baseline(sk, temporal_mask, joint_mask)
        features = self.features(sk, temporal_mask, joint_mask, frame_times, baseline['logits'])
        logits = torch.stack((self.onset_logit(features), baseline['logits'][:, 1]), dim=1)
        return dict(logits=logits, weak_onset_logits=logits[:, 0], fight_logits=logits[:, 1],
                    valid_window=baseline['valid_window'])
