"""Audit published CAVIAR fighter boxes against frozen, label-blind pose caches."""

import argparse
from itertools import product
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from src.foundation_io import sha256, write_json
from src.pose_sequences import load_cache


XML = {'Fight_Chase': 'fcgt.xml', 'Fight_RunAway1': 'fra1gt.xml',
       'Fight_RunAway2': 'fra2gt.xml', 'Fight_OneManDown': 'fomdgt1.xml'}


def iou(a, b):
    left = max(float(a[0]), float(b[0])); top = max(float(a[1]), float(b[1]))
    right = min(float(a[2]), float(b[2])); bottom = min(float(a[3]), float(b[3]))
    intersection = max(0., right-left)*max(0., bottom-top)
    area_a = max(0., float(a[2]-a[0]))*max(0., float(a[3]-a[1]))
    area_b = max(0., float(b[2]-b[0]))*max(0., float(b[3]-b[1]))
    union = area_a+area_b-intersection
    return intersection/union if union else 0.


def best_unique_matches(ground_truth, predictions, minimum_iou=.3):
    """Maximize matched people, then IoU, with distinct detector boxes."""
    if not ground_truth or not len(predictions):
        return []
    if len(ground_truth) > 2:
        raise ValueError('This audit is restricted to dyadic scenes')
    overlaps = [[iou(gt, box) for box in predictions] for gt in ground_truth]
    best = []
    best_key = (-1, -1.)
    for assignment in product(range(-1, len(predictions)), repeat=len(ground_truth)):
        selected = [pi for pi in assignment if pi >= 0]
        if len(selected) != len(set(selected)):
            continue
        matches = [(gi, pi, overlaps[gi][pi]) for gi, pi in enumerate(assignment)
                   if pi >= 0 and overlaps[gi][pi] >= minimum_iou]
        key = (len(matches), sum(item[2] for item in matches))
        if key > best_key:
            best, best_key = matches, key
    return best


def published_fighters(xml_path):
    frames = {int(f.attrib['number']): f for f in ET.parse(xml_path).getroot().findall('frame')}
    ids = {member.strip() for frame in frames.values() for group in frame.findall('./grouplist/group')
           if (group.findtext('.//role') or '').strip() == 'fighters'
           and (group.findtext('.//situation') or '').strip() == 'joining'
           for member in (group.findtext('members') or '').split(',')}
    if len(ids) != 2:
        raise ValueError(f'Expected exactly two published future fighters in {xml_path}')
    return frames, sorted(ids)


def audit_cache(cache, xml_path, fighter_ids, onset, minimum_iou=.3):
    arrays, _ = load_cache(cache)
    frames = {int(f.attrib['number']): f for f in ET.parse(xml_path).getroot().findall('frame')}
    counts = {'sampled_frames': 0, 'frames_with_two_gt': 0, 'frames_with_any_detection': 0,
              'gt_person_observations': 0, 'matched_person_observations': 0,
              'frames_with_both_matched': 0, 'frames_with_two_tracks': 0}
    assigned_ids = {person: [] for person in fighter_ids}
    for i, t in enumerate(arrays['t']):
        if not 1 <= onset-float(t) <= 3:
            continue
        counts['sampled_frames'] += 1
        frame = frames.get(int(arrays['frame_index'][i]))
        if frame is None:
            raise ValueError('Pose cache frame has no publisher XML frame')
        gt = {}
        for obj in frame.findall('./objectlist/object'):
            if obj.attrib['id'] not in fighter_ids or (obj.findtext('appearance') or '').strip() == 'disappear':
                continue
            box = obj.find('box')
            if box is None:
                continue
            cx, cy, w, h = (float(box.attrib[key]) for key in ('xc', 'yc', 'w', 'h'))
            gt[obj.attrib['id']] = [cx-w/2, cy-h/2, cx+w/2, cy+h/2]
        first, last = arrays['frame_offsets'][i:i+2]
        boxes = arrays['boxes'][first:last]
        track_ids = arrays['track_ids'][first:last]
        counts['frames_with_any_detection'] += bool(len(boxes))
        counts['frames_with_two_tracks'] += len(track_ids) >= 2
        people = [person for person in fighter_ids if person in gt]
        counts['gt_person_observations'] += len(people)
        counts['frames_with_two_gt'] += len(people) == 2
        matches = best_unique_matches([gt[person] for person in people], boxes, minimum_iou)
        counts['matched_person_observations'] += len(matches)
        counts['frames_with_both_matched'] += len(people) == 2 and len(matches) == 2
        for gi, pi, _ in matches:
            assigned_ids[people[gi]].append(int(track_ids[pi]))
    counts['fighter_ids'] = fighter_ids
    counts['matched_tracker_ids'] = {person: sorted(set(ids)) for person, ids in assigned_ids.items()}
    return counts


def main(args):
    pilot = json.loads(args.pilot.read_text())
    nano = json.loads(args.nano.read_text())
    small = json.loads(args.small.read_text())
    if (pilot['schema'] != 'c3_caviar_pilot_audit_v1'
            or nano['manifest_sha256'] != sha256(args.pilot)
            or small['manifest_sha256'] != sha256(args.pilot)
            or small['reference_sha256'] != sha256(args.nano)
            or small['coverage_only'] is not True
            or nano['checkpoint_sha256'] != small['checkpoint_sha256']):
        raise ValueError('CAVIAR pilot receipts are incompatible')
    results = []
    for index, scene in enumerate(pilot['scenes'][:4]):
        name = scene['scenario']; xml = args.pilot.parent/'raw'/XML[name]
        if sha256(xml) != scene['xml_sha256']:
            raise ValueError('Publisher XML changed')
        frames, fighters = published_fighters(xml)
        del frames
        row = {'scenario': name, 'fight_state_onset_s': scene['fight_state_onset_s']}
        for label, receipt in (('nano', nano['scenes'][index]), ('small', small['scenes'][index])):
            if receipt['scenario'] != name or sha256(receipt['cache_path']) != receipt['cache_sha256']:
                raise ValueError('Cache identity changed')
            row[label] = audit_cache(receipt['cache_path'], xml, fighters, scene['fight_state_onset_s'], args.iou)
        results.append(row)
    write_json(args.out, {'schema': 'c3_caviar_pair_tracking_audit_v1',
                          'label_use': 'publisher future fighter IDs used for retrospective evaluation only',
                          'iou_threshold': args.iou, 'locked_test_used': False, 'scenes': results})
    for row in results:
        print(row['scenario'], 'both matched', row['nano']['frames_with_both_matched'],
              '->', row['small']['frames_with_both_matched'], 'of', row['nano']['frames_with_two_gt'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('data/caviar_pilot_v1/audit.json'))
    parser.add_argument('--nano', type=Path, default=Path('outputs/caviar_pose_recovery_v1/comparison.json'))
    parser.add_argument('--small', type=Path, default=Path('outputs/caviar_pose_s_coverage_v1/comparison.json'))
    parser.add_argument('--out', type=Path, default=Path('outputs/caviar_pose_s_coverage_v1/pair_tracking.json'))
    parser.add_argument('--iou', type=float, default=.3)
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error('IoU threshold must be in (0,1]')
    main(args)
