"""Run from Component 03: python -B -m src.response_forecast --help."""
import argparse
import csv
import html
import json
from pathlib import Path
import sys

import numpy as np
import torch

from src.foundation_io import sha256, write_json, write_csv, write_new
from . import SCHEMA, VARIANTS
from .data import COMPONENT, prepare, read_json, new_output, load_cohort, assign_roles
from .evaluation import predict_sources, continuous_report, classification_report, paired_bootstrap
from .training import fit, load_selected


def save_predictions(output, records):
    write_json(output/'scores.json', dict(schema=SCHEMA, records=records, operational_alerts_enabled=False,
        semantics='Research scores; calibration and real-time early-warning performance not established'))
    rows = []
    for record in records:
        r = dict(record)
        for key in ('risk_scores', 'track_ids', 'targets', 'target_mask'):
            r[key] = json.dumps(r[key])
        rows.append(r)
    if rows:
        write_csv(output/'scores.csv', rows)


def report_html(output, report):
    content = '<!doctype html><meta charset="utf-8"><title>RCF research result</title><style>body{max-width:1100px;margin:35px auto;font:16px system-ui}pre{white-space:pre-wrap}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}</style>'
    content += '<h1>RCF-Net research result</h1><p>Operational notifications disabled. Research results do not establish intent or real-time performance.</p>'
    content += '<p><a href="scores.csv">Scores CSV</a> | <a href="scores.json">Scores JSON</a> | <a href="evaluation.json">Evaluation JSON</a></p>'
    if (output/'forecast_curves.png').exists():
        content += '<img style="max-width:100%" src="forecast_curves.png" alt="Forecast precision recall curves">'
    content += '<pre>'+html.escape(json.dumps(report, indent=2))+'</pre>'
    write_new(output/'index.html', content)


def research_figures(output, records):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return dict(written=False, reason='Optional matplotlib unavailable; exact scores and metrics are exported')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for horizon in (1, 2, 3):
        valid = [r for r in records if r['target_mask'][0] and r['risk_scores'] is not None]
        if not valid:
            continue
        y = np.array([0 < r['targets'][0] <= horizon for r in valid], int)
        p = np.array([r['risk_scores'][horizon-1] for r in valid])
        points = []
        for threshold in np.linspace(0, 1, 101):
            pred = p >= threshold; tp = (pred & (y == 1)).sum()
            points.append((tp/max(1, y.sum()), tp/max(1, pred.sum())))
        axes[0].plot(*np.array(points).T, label=f'Within {horizon}s')
        for lo in np.arange(0, 1, .1):
            chosen = (p >= lo) & (p <= lo+.1 if lo >= .9 else p < lo+.1)
            if chosen.any(): axes[1].scatter(p[chosen].mean(), y[chosen].mean(), s=18)
    axes[0].set(xlabel='Recall', ylabel='Precision', xlim=(0,1), ylim=(0,1))
    if axes[0].lines: axes[0].legend()
    axes[1].plot([0,1], [0,1], '--', color='gray'); axes[1].set(xlabel='Mean research score', ylabel='Observed frequency', xlim=(0,1), ylim=(0,1))
    fig.suptitle('Exploratory contact forecasting; source-separated uncertainty reported separately')
    fig.tight_layout(); fig.savefig(output/'forecast_curves.png', dpi=180); fig.savefig(output/'forecast_curves.pdf'); plt.close(fig)
    return dict(written=True, files=['forecast_curves.png', 'forecast_curves.pdf'])


def render_prediction(row, records, output):
    """Reuse existing pose drawing and bounded source clock; label only RCF scores."""
    import cv2
    from src.pose_sequences import load_cache
    from src.occlusion import draw_pose_evidence
    import shutil
    import subprocess
    arrays, meta = load_cache(row['pose_cache'])
    capture = cv2.VideoCapture(row['media'])
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not capture.isOpened() or fps <= 0:
        raise ValueError('Cannot decode source video')
    scale = min(1., 960/max(1, width)); w = int(width*scale)//2*2; h = int(height*scale)//2*2
    target = output/'annotated.mp4'
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h+96))
    if not writer.isOpened():
        capture.release(); raise ValueError('Cannot create annotated playback')
    first, last = (int(np.ceil(v*fps)) for v in row['bounds_s'])
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    position = -1
    try:
        for frame_number in range(first, last):
            okay, frame = capture.read()
            if not okay:
                raise ValueError('Source recording ended before declared bounds')
            t = frame_number/fps
            canvas = np.zeros((h+96, w, 3), np.uint8); canvas[:h] = cv2.resize(frame, (w, h))
            j = int(np.searchsorted(arrays['t'], t, side='right'))-1
            if j >= 0 and t-arrays['t'][j] < .1:
                draw_pose_evidence(canvas, dict(arrays, _source_width=width, _source_height=height), j, w, h)
            while position+1 < len(records) and records[position+1]['t_s'] <= t:
                position += 1
            record = records[position] if position >= 0 else None
            lines = [f'Original time {t:.2f}s | RCF research only',
                     'No usable forecast' if not record or record['risk_scores'] is None else
                     'Contact <=1/2/3s scores: '+' / '.join(f'{v:.3f}' for v in record['risk_scores']),
                     'Observed skeletons; scores are not evidence of intent or proven real-time warning']
            for i, words in enumerate(lines):
                cv2.putText(canvas, words, (8, h+22+i*28), cv2.FONT_HERSHEY_SIMPLEX, .43, (230, 230, 230), 1)
            writer.write(canvas)
    finally:
        capture.release(); writer.release()
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        browser = output/'demo.mp4'
        subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-n', '-i', str(target), '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(browser)], check=True, capture_output=True)
        return dict(path=str(browser), browser_codec='h264', context_start_s=row['bounds_s'][0])
    return dict(path=str(target), browser_codec='mp4v; browser compatibility depends on installed codecs',
                context_start_s=row['bounds_s'][0])


def evaluate(args):
    model, ck, selection = load_selected(args.checkpoint, args.selection, args.data)
    meta = read_json(Path(args.data)/'metadata.json')
    role = 'final' if args.final else 'dev'
    rows = [r for r in meta['source_records'] if r['role'] == role]
    if not rows:
        raise ValueError(f'No {role} sources; do not replace a final evaluation with development data')
    if any(r.get('review') is None for r in rows):
        raise ValueError('Every evaluation source needs independent review consensus')
    output = new_output(args.out_dir)
    if args.extract_missing:
        from src.pose_sequences import extract_video
        for row in rows:
            if row.get('kind', 'video') == 'video' and not row.get('pose_cache'):
                cache, _ = extract_video(dict(video=row['media'], video_id=row['source_id'], content_sha256=row['source_sha256']),
                    output/'pose_cache', weights=args.weights or str(COMPONENT/'yolo11n-pose.pt'),
                    start=row['bounds_s'][0], end=row['bounds_s'][1], device='cpu')
                row['pose_cache'] = str(cache.resolve())
    records = predict_sources(model, rows, ck['frames'], ck['temperature'], trained_heads=ck['trained_heads'])
    continuous = continuous_report(records, rows, selection['threshold'])
    report = dict(schema=SCHEMA, role=role, checkpoint_sha256=sha256(args.checkpoint),
        dataset_metadata_sha256=sha256(Path(args.data)/'metadata.json'),
        cohort_manifest_sha256=meta['manifest_sha256'], reviews_sha256=meta['reviews_sha256'],
        selection_sha256=sha256(args.selection), continuous=continuous, classification=classification_report(records),
        calibration_status='Report reliability and Brier on held-out data; internal temperature is not independent validation',
        model_seconds=sum(r['model_seconds'] for r in records), latency_scope='Model only; ASR/pose extraction excluded. No real-time claim.',
        operational_alerts_enabled=False, targets=dict(metric='first_warning_recall',
            minimum_early_event_recall=.6, maximum_false_warnings_per_hour=1., minimum_recall_gain=.1))
    if args.reference:
        reference = read_json(args.reference)
        if (reference['cohort_manifest_sha256'] != report['cohort_manifest_sha256'] or
                reference['reviews_sha256'] != report['reviews_sha256'] or reference['role'] != role):
            raise ValueError('Reference must use the same cohort, reviews and evaluation role')
        report['paired_comparison'] = paired_bootstrap(continuous, reference['continuous'])
    fph = continuous['false_warnings_per_hour']; recall = continuous['first_warning_recall']
    comparison = report.get('paired_comparison', {})
    report['research_targets_met'] = bool(role == 'final' and continuous['normal_hours'] >= 10 and
        fph is not None and fph <= 1 and recall is not None and recall >= .6 and
        comparison.get('established_improvement') and comparison.get('first_warning_recall_gain', 0) >= .1)
    report['figures'] = research_figures(output, records)
    save_predictions(output, records); write_json(output/'evaluation.json', report); report_html(output, report)
    return report


def predict(args):
    from src.pose_sequences import extract_video
    model, ck, selection = load_selected(args.checkpoint, args.selection)
    output = new_output(args.out_dir)
    media = Path(args.video).resolve()
    if not np.isfinite([args.start, args.seconds]).all() or args.start < 0 or args.seconds <= 0:
        raise ValueError('Positive duration and nonnegative start required')
    row = dict(source_id='user_recording', source_group=sha256(media), source_sha256=sha256(media),
        media=str(media), role='dev', bounds_s=[args.start, args.start+args.seconds], review=None)
    # Reuse source/holdout protection; no fake human annotations are supplied.
    temporary = output/'input.json'; write_json(temporary, dict(schema=SCHEMA, sources=[row]))
    load_cohort(temporary)
    if args.pose_cache:
        row['pose_cache'] = str(Path(args.pose_cache).resolve())
    else:
        cache, _ = extract_video(dict(video=str(media), video_id=row['source_id'], content_sha256=row['source_sha256']),
            output/'pose_cache', weights=args.weights or str(COMPONENT/'yolo11n-pose.pt'),
            start=args.start, end=args.start+args.seconds, device='cpu')
        row['pose_cache'] = str(cache.resolve())
    if args.speech_cache:
        row['speech_cache'] = str(Path(args.speech_cache).resolve())
    records = predict_sources(model, [row], ck['frames'], ck['temperature'], trained_heads=ck['trained_heads'])
    save_predictions(output, records)
    report = dict(schema=SCHEMA, checkpoint_sha256=sha256(args.checkpoint), source_sha256=row['source_sha256'],
        decisions=len(records), usable_decisions=sum(r['valid_pose'] for r in records),
        trained_heads=ck['trained_heads'], threshold=selection['threshold'], operational_alerts_enabled=False,
        research_only=True, score_semantics='uncalibrated research scores; internal development temperature applied',
        novelty_or_accuracy_demonstrated=False, latency_scope='Recorded causal replay; not a real-time validation')
    if args.render:
        report['annotated_video'] = render_prediction(row, records, output)
    write_json(output/'prediction.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--pilot', action='store_true'); p.add_argument('--manifest'); p.add_argument('--reviews', nargs='*', default=[])
    p.add_argument('--out-dir', required=True); p.add_argument('--frames', type=int, choices=(48, 91), default=91)
    p.add_argument('--extract-missing', action='store_true'); p.add_argument('--weights'); p.add_argument('--speech-index')
    p = sub.add_parser('review-forms'); p.add_argument('--manifest', required=True); p.add_argument('--out-dir', required=True)
    p = sub.add_parser('split'); p.add_argument('--manifest', required=True); p.add_argument('--out-dir', required=True)
    p = sub.add_parser('speech-cache')
    p.add_argument('--media', required=True); p.add_argument('--start', type=float, default=0.); p.add_argument('--seconds', type=float, required=True)
    p.add_argument('--language', choices=('si', 'ta', 'en')); p.add_argument('--download-models', action='store_true'); p.add_argument('--out-dir', required=True)
    for name in ('train', 'suite'):
        p = sub.add_parser(name); p.add_argument('--data', required=True); p.add_argument('--out-dir', required=True)
        p.add_argument('--epochs', type=int, default=40); p.add_argument('--task', choices=('physical', 'verbal'), default='physical')
        if name == 'train':
            p.add_argument('--variant', choices=VARIANTS, default='full'); p.add_argument('--seed', type=int, choices=(73, 101, 137), default=73)
    for name in ('evaluate', 'predict'):
        p = sub.add_parser(name); p.add_argument('--checkpoint', required=True); p.add_argument('--selection', required=True)
        p.add_argument('--out-dir', required=True); p.add_argument('--weights')
        if name == 'evaluate':
            p.add_argument('--data', required=True); p.add_argument('--final', action='store_true')
            p.add_argument('--reference'); p.add_argument('--extract-missing', action='store_true')
        else:
            p.add_argument('--video', required=True); p.add_argument('--start', type=float, default=0.)
            p.add_argument('--seconds', type=float, default=30.); p.add_argument('--pose-cache'); p.add_argument('--speech-cache'); p.add_argument('--render', action='store_true')
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.command == 'prepare':
        if args.pilot:
            from .review import pilot
            return dict(review_pack=str(pilot(args.out_dir)), verified_labels_created=0)
        if not args.manifest:
            parser.error('prepare requires --manifest or --pilot')
        return prepare(args.manifest, args.reviews, args.out_dir, args.frames, args.extract_missing, args.weights, args.speech_index)
    if args.command == 'review-forms':
        from .review import export_forms
        output = new_output(args.out_dir); export_forms(args.manifest, output)
        return dict(review_pack=str(output), verified_labels_created=0)
    if args.command == 'split':
        cohort = read_json(args.manifest); output = new_output(args.out_dir)
        cohort['sources'] = assign_roles(cohort['sources']); write_json(output/'cohort.json', cohort)
        return dict(manifest=str(output/'cohort.json'), seed=73)
    if args.command == 'speech-cache':
        from .speech import cache_speech
        output = new_output(args.out_dir)
        return cache_speech(args.media, output/'speech.npz', args.start, args.start+args.seconds, args.language, args.download_models)
    if args.command == 'train':
        return fit(args.data, args.out_dir, args.variant, args.seed, args.epochs, args.task)
    if args.command == 'suite':
        from .data import readiness
        meta = read_json(Path(args.data)/'metadata.json')
        check = readiness(meta['summary'], args.task)
        if not check['ready']:
            raise ValueError('Suite blocked: '+'; '.join(check['blockers']))
        output = new_output(args.out_dir); results = []
        for variant in VARIANTS:
            for seed in (73, 101, 137):
                selected = fit(args.data, output/f'{variant}_{seed}', variant, seed, args.epochs, args.task)
                results.append(dict(variant=variant, seed=seed, checkpoint_sha256=selected['checkpoint_sha256']))
        report = dict(schema=SCHEMA, fits=results, final_sources_used=False,
            selection_rule='Report all predeclared variants/seeds; never select from final results')
        write_json(output/'suite.json', report); return report
    return evaluate(args) if args.command == 'evaluate' else predict(args)


if __name__ == '__main__':
    try:
        answer = main()
        # Avoid dumping raw reviews or transcript evidence into the terminal.
        print(json.dumps({k: v for k, v in answer.items() if k not in ('source_records', 'development')}, indent=2, default=str))
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as exc:
        print(f'RCF: {exc}', file=sys.stderr)
        raise SystemExit(2)
