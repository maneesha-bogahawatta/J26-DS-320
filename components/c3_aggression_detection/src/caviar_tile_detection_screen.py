"""Label-blind overlapping-tile screen for small CAVIAR people; no model fitting."""

import argparse
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from src.audit_caviar_pair_tracking import XML, best_unique_matches, iou, published_fighters
from src.foundation_io import sha256, write_json


def tile_origins(width, height):
    """Nine half-frame tiles with 50% overlap, independent of scene labels."""
    tile_width, tile_height = width//2, height//2
    return [(x, y, tile_width, tile_height)
            for y in (0, height//4, height-tile_height)
            for x in (0, width//4, width-tile_width)]


def suppress_duplicates(boxes, scores, threshold=.5):
    order = sorted(range(len(boxes)), key=lambda i: (-scores[i], i))
    keep = []
    for index in order:
        if all(iou(boxes[index], boxes[prior]) <= threshold for prior in keep):
            keep.append(index)
    return keep


def detect(model, image, image_size, confidence):
    result = model.predict(image, classes=[0], imgsz=image_size, conf=confidence,
                           device='cpu', verbose=False)[0]
    if result.boxes is None:
        return [], []
    return result.boxes.xyxy.cpu().numpy().tolist(), result.boxes.conf.cpu().numpy().tolist()


def select_frames(xml_frames, onset_frame, limit):
    eligible = [number for number in sorted(xml_frames) if 25 <= onset_frame-number <= 75]
    if len(eligible) < limit:
        raise ValueError('Insufficient published frames for the fixed 1–3-second window')
    indices = np.linspace(0, len(eligible)-1, limit, dtype=int)
    return [eligible[i] for i in indices]


def evaluate(args):
    pilot = json.loads(args.pilot.read_text())
    if pilot.get('schema') != 'c3_caviar_pilot_audit_v1' or pilot.get('locked_test_used') is not False:
        raise ValueError('Expected the frozen publisher pilot receipt')
    if args.frames_per_scene < 2:
        raise ValueError('Need at least two sampled frames per scene')
    weights_hash = sha256(args.weights)
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ['YOLO_CONFIG_DIR'] = str(args.out.resolve()/'ultralytics')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from ultralytics import YOLO
    model = YOLO(str(args.weights.resolve()))
    if model.task != 'pose' or model.model.kpt_shape != [17, 3]:
        raise ValueError('Expected a COCO-17 pose detector')
    results = []
    for scene in pilot['scenes'][:4]:
        name = scene['scenario']
        raw = args.pilot.parent/'raw'
        video, xml = raw/f'{name}.mpg', raw/XML[name]
        if sha256(video) != scene['video_sha256'] or sha256(xml) != scene['xml_sha256']:
            raise ValueError('Publisher source changed')
        frames, fighters = published_fighters(xml)
        onset_frame = scene['states']['fighting']['first_frame']
        chosen = select_frames(frames, onset_frame, args.frames_per_scene)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-25.) > 1e-5:
            raise ValueError('Expected official 25-FPS CAVIAR MPEG')
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        counts = {'frames': 0, 'gt_persons': 0, 'full_matched_persons': 0,
                  'tiled_matched_persons': 0, 'full_both_frames': 0, 'tiled_both_frames': 0,
                  'full_detections': 0, 'tiled_detections': 0}
        elapsed = {'full_seconds': 0., 'tiled_seconds': 0.}
        wanted = set(chosen)
        for number in range(max(chosen)+1):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Video decoded before published frame {number}')
            if number not in wanted:
                continue
            gt = []
            for person in fighters:
                obj = next((o for o in frames[number].findall('./objectlist/object')
                            if o.attrib['id'] == person and (o.findtext('appearance') or '').strip() != 'disappear'), None)
                if obj is None:
                    continue
                box = obj.find('box')
                cx, cy, w, h = [float(box.attrib[k]) for k in ('xc', 'yc', 'w', 'h')]
                gt.append([cx-w/2, cy-h/2, cx+w/2, cy+h/2])
            full_start = time.monotonic()
            full_boxes, _ = detect(model, image, 960, .10)
            elapsed['full_seconds'] += time.monotonic()-full_start
            tile_start = time.monotonic()
            tile_boxes, tile_scores = [], []
            for x, y, w, h in tile_origins(width, height):
                boxes, scores = detect(model, image[y:y+h, x:x+w], 640, .10)
                tile_boxes += [[box[0]+x, box[1]+y, box[2]+x, box[3]+y] for box in boxes]
                tile_scores += scores
            kept = suppress_duplicates(tile_boxes, tile_scores)
            tile_boxes = [tile_boxes[i] for i in kept]
            elapsed['tiled_seconds'] += time.monotonic()-tile_start
            full_matches = best_unique_matches(gt, full_boxes, .3)
            tiled_matches = best_unique_matches(gt, tile_boxes, .3)
            counts['frames'] += 1
            counts['gt_persons'] += len(gt)
            counts['full_matched_persons'] += len(full_matches)
            counts['tiled_matched_persons'] += len(tiled_matches)
            counts['full_both_frames'] += len(gt) == 2 and len(full_matches) == 2
            counts['tiled_both_frames'] += len(gt) == 2 and len(tiled_matches) == 2
            counts['full_detections'] += len(full_boxes)
            counts['tiled_detections'] += len(tile_boxes)
        cap.release()
        results.append({'scenario': name, 'source_sha256': scene['video_sha256'],
                        'sampled_frame_numbers': chosen, **counts,
                        **{key: round(value, 3) for key, value in elapsed.items()}})
        print(name, 'both detected', counts['full_both_frames'], '->', counts['tiled_both_frames'],
              'of', counts['frames'], flush=True)
    write_json(args.out/'comparison.json', {'schema': 'c3_caviar_tile_detection_screen_v1',
        'pilot_sha256': sha256(args.pilot), 'weights_sha256': weights_hash,
        'settings': {'full_image_size': 960, 'tile_image_size': 640, 'tile_grid': '3x3_half_frame_50pct_overlap',
                     'confidence': .10, 'duplicate_iou': .5, 'ground_truth_iou': .3},
        'scope': 'Detection only, no tracking or violence model scoring; future fighter IDs used only for evaluation',
        'locked_test_used': False, 'scenes': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('data/caviar_pilot_v1/audit.json'))
    parser.add_argument('--weights', type=Path, default=Path('weights/pose_candidates/yolo11s-pose.pt'))
    parser.add_argument('--frames-per-scene', type=int, default=10)
    parser.add_argument('--out', type=Path, required=True)
    evaluate(parser.parse_args())
