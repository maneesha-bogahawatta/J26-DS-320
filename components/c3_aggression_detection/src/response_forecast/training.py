"""CPU fitting and immutable development-only selection; final sources stay sealed."""
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.foundation_io import sha256, write_json
from . import SCHEMA
from .data import WindowDataset, new_output, readiness, read_json
from .model import ResponseForecastNet, research_loss
from .evaluation import predict_sources, select_threshold, binary_metrics


def implementation_hashes():
    return {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob('*.py'))}


def forward_batch(model, batch):
    return model(**{k: batch[k] for k in ('sk', 'temporal_mask', 'observed_mask', 'frame_times', 'speech', 'speech_available')})


def fit(folder, output, variant='full', seed=73, epochs=40, task='physical'):
    if seed not in (73, 101, 137) or not 1 <= epochs <= 40 or task not in ('physical', 'verbal'):
        raise ValueError('Use a predeclared seed, task and 1..40 epochs')
    folder = Path(folder); meta = read_json(folder/'metadata.json')
    check = readiness(meta['summary'], task)
    if not check['ready']:
        raise ValueError('Training blocked: '+'; '.join(check['blockers']))
    torch.set_num_threads(2); torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    train = WindowDataset(folder, 'fit'); dev = WindowDataset(folder, 'dev')
    output = new_output(output)
    model = ResponseForecastNet(variant)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters >= 1_000_000:
        raise ValueError('Forecasting parameter budget exceeded')
    available = train.arrays['speech_available'].astype(bool)
    if available.any():
        features = train.arrays['speech'][available]
        with torch.no_grad():
            model.speech_mean.copy_(torch.from_numpy(features.mean(0)))
            model.speech_scale.copy_(torch.from_numpy(features.std(0).clip(.01)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=16, shuffle=True, generator=generator, num_workers=0)
    development = DataLoader(dev, batch_size=16, shuffle=False, num_workers=0)
    best = -float('inf'); stale = 0; history = []; selected_logits = selected_labels = None
    checkpoint_path = output/'model.pt'
    active_parameters = 0
    for epoch in range(epochs):
        model.train(); losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            result = forward_batch(model, batch)
            loss = research_loss(result, batch)['total']
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite fitting loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            active_parameters = max(active_parameters, sum(p.numel() for p in model.parameters() if p.grad is not None))
            optimizer.step(); losses.append(float(loss.detach()))
        model.eval(); scores = []; labels = []; all_logits = []; all_labels = []
        with torch.no_grad():
            for batch in development:
                result = forward_batch(model, batch)
                col = 2 if task == 'verbal' else 0
                mask = batch['target_mask'][:, col] & (result['verbal_available'] if task == 'verbal' else result['valid_pose'])
                value = result['verbal_logit'].sigmoid() if task == 'verbal' else result['risk_scores'][:, 2]
                scores.extend(value[mask].tolist()); labels.extend((batch['targets'][mask, col] > 0).int().tolist())
                physical_mask = batch['target_mask'][:, 0] & result['valid_pose']
                all_logits.append(result['forecast_logits'][physical_mask]); all_labels.append(batch['targets'][physical_mask, 0])
        metric = binary_metrics(labels, scores)
        ap = metric.get('average_precision')
        if ap is None:
            raise ValueError('Eligible development predictions must include both classes')
        history.append(dict(epoch=epoch+1, loss=float(np.mean(losses)), development_average_precision=ap))
        print(f'epoch={epoch+1} loss={np.mean(losses):.5f} development_AP={ap:.5f}', flush=True)
        if ap > best+1e-8:
            best = ap; stale = 0
            # Only this new experiment's checkpoint is replaced during fitting.
            torch.save(dict(schema=SCHEMA, state=model.state_dict(), variant=variant, task=task,
                seed=seed, frames=meta['frames'], epoch=epoch+1, parameters=parameters,
                dataset_metadata_sha256=sha256(folder/'metadata.json'),
                implementation_sha256=implementation_hashes(),
                cohort_manifest_sha256=meta['manifest_sha256'], operational_alerts_enabled=False,
                scientific_performance_established=False), checkpoint_path)
            selected_logits = torch.cat(all_logits); selected_labels = torch.cat(all_labels)
        else:
            stale += 1
        if stale >= 6:
            break
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state'])
    temperature = 1.
    if task == 'physical' and len(selected_labels):
        candidates = (.5, .75, 1., 1.5, 2., 3.)
        temperature = min(candidates, key=lambda t: float(torch.nn.functional.cross_entropy(selected_logits/t, selected_labels.long())))
    trained = {}
    for name, col in (('forecast', 0), ('physical', 1), ('verbal', 2)):
        summary = meta['summary']['fit']; n = summary['labels'][col]; p = summary['positives'][col]
        trained[name] = bool(p > 0 and n > p)
    checkpoint.update(temperature=temperature, trained_heads=trained,
        normalization_source='fitting speech only', calibration_status='internal_development_temperature_only')
    torch.save(checkpoint, checkpoint_path)
    dev_rows = [r for r in meta['source_records'] if r['role'] == 'dev']
    records = predict_sources(model, dev_rows, meta['frames'], temperature, trained_heads=trained)
    selected = select_threshold(records, dev_rows)
    checkpoint['frozen_operating_point'] = {k: selected[k] for k in ('threshold', 'policy', 'budget_supported')}
    torch.save(checkpoint, checkpoint_path)
    selected.update(schema=SCHEMA, checkpoint_sha256=sha256(checkpoint_path),
        dataset_metadata_sha256=sha256(folder/'metadata.json'), cohort_manifest_sha256=meta['manifest_sha256'],
        task=task, seed=seed, temperature=temperature, final_sources_used=False,
        language_pilot_only=task == 'verbal')
    write_json(output/'selection.json', selected)
    write_json(output/'training.json', dict(history=history, selected_epoch=checkpoint['epoch'],
        optimizer=dict(name='AdamW', lr=.001, weight_decay=.0001, batch_size=16, dropout=.2, patience=6),
        losses=dict(forecast=1., physical=.3, verbal=.3, contrastive=.1),
        trained_heads=trained, parameters=parameters, active_gradient_parameters=active_parameters, final_sources_used=False,
        evidence='Software fitting completed; operational early-warning performance is not established'))
    return selected


def load_selected(checkpoint_path, selection_path, folder=None):
    selection = read_json(selection_path)
    if selection.get('schema') != SCHEMA or sha256(checkpoint_path) != selection.get('checkpoint_sha256'):
        raise ValueError('Checkpoint differs from frozen development selection')
    ck = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if ck.get('schema') != SCHEMA or ck.get('operational_alerts_enabled') is not False:
        raise ValueError('Expected isolated research checkpoint')
    if ck.get('implementation_sha256') != implementation_hashes():
        raise ValueError('Research implementation changed since fitting; preserve provenance and fit a new version')
    if selection.get('dataset_metadata_sha256') != ck.get('dataset_metadata_sha256'):
        raise ValueError('Selection/checkpoint data identity mismatch')
    if (selection.get('threshold') != ck.get('frozen_operating_point', {}).get('threshold') or
            selection.get('temperature') != ck.get('temperature')):
        raise ValueError('Threshold/temperature differs from frozen checkpoint policy')
    if folder is not None and sha256(Path(folder)/'metadata.json') != selection['dataset_metadata_sha256']:
        raise ValueError('Prepared cohort differs from frozen selection')
    model = ResponseForecastNet(ck['variant'])
    model.load_state_dict(ck['state'], strict=True); model.eval()
    return model, ck, selection
