"""Predeclared CPU fitting-loss ablation; select exclusively on UBI development."""

import argparse
from pathlib import Path

import torch

from src.cpu_early_fusion import run


EXPERIMENTS = {
    'history_mask': dict(pose=False, training={}),
    'source_ranking': dict(pose=False, training=dict(rank_weight=.1)),
    'hard_negatives': dict(pose=False, training=dict(hard_negative_strength=3.)),
    'hard_negatives_ranking': dict(pose=False,
        training=dict(hard_negative_strength=3., rank_weight=.1)),
    'regularized_hard_negatives_ranking': dict(pose=False,
        training=dict(hard_negative_strength=3., rank_weight=.1, penalty=.3)),
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--control-manifest', type=Path, required=True)
    parser.add_argument('--control-features', type=Path, required=True)
    parser.add_argument('--locked', type=Path, default=Path('data/foundation/v1/ubi_locked.csv'))
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args(), experiments=EXPERIMENTS)
