"""Audit publisher person and interpersonal boxes before published first contact.

Annotation IDs and future fight participants are used only for retrospective
coverage analysis. They are never supplied to inference or model fitting.
"""

import json
from pathlib import Path
from zipfile import ZipFile

from src.foundation_io import sha256, write_json


ROOT = Path('outputs/first_contact_full_v1/redid')
TIMEBASES = Path('outputs/first_contact_annotations_v1/redid_avi_timebases.json')


def rows(archive, name, columns):
    parsed = []
    for line in archive.read(name).decode('utf-8').splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != columns:
            raise ValueError(f'Unexpected publisher row in {name}: {line}')
        parsed.append(parts)
    return parsed


def coverage(frames, people, first_id, second_id):
    both = sum({first_id, second_id} <= people.get(frame, set()) for frame in frames)
    either = sum(bool({first_id, second_id} & people.get(frame, set())) for frame in frames)
    return dict(frames=len(frames), either=either, both=both)


def run(out=Path('outputs/redid_pair_annotation_audit_v1')):
    release = json.loads((ROOT/'download.json').read_text())
    timebases = json.loads(TIMEBASES.read_text())['timebases']
    if release['annotation_sha256'] != sha256(ROOT/'actions_bboxes.zip'):
        raise ValueError('Action annotations changed')
    results = []
    with (ZipFile(ROOT/'actions_bboxes.zip') as actions,
          ZipFile(ROOT/'person_bboxes.zip') as persons,
          ZipFile(ROOT/'interpersonal.zip') as interaction):
        for member in release['members']:
            source = Path(member['file']).stem
            action_rows = rows(actions, f'actions_annotations/{source}_act.txt', 5)
            fight = sorted((r for r in action_rows if r[3]=='fight'), key=lambda r: int(r[0]))
            if not fight or int(fight[0][0]) != member['first_contact_frame']:
                raise ValueError(f'First fight action no longer matches contact receipt: {source}')
            contact, _, first_id, _, second_id = fight[0]
            if first_id == second_id:
                raise ValueError(f'Duplicate fight participant IDs: {source}')
            tb = timebases[source]
            fps = tb['fps_numerator']/tb['fps_denominator']
            people = {}
            for frame, x, y, w, h, kind, person_id in rows(
                    persons, f'annotation/{source}_ann.txt', 7):
                if kind != 'person':
                    continue
                people.setdefault(int(frame), set()).add(person_id)
            space = {int(r[0]) for r in rows(interaction,
                                               f'interpersonal/{source}_int.txt', 7)}
            target = [frame for frame in range(tb['frame_count'])
                      if 1. <= (int(contact)-frame)/fps <= 3.]
            relevant = coverage(target, people, first_id, second_id)
            relevant['interpersonal_box_frames'] = sum(frame in space for frame in target)
            relevant.update(source=source, contact_frame=int(contact), fps=fps,
                            participant_ids=[first_id, second_id])
            results.append(relevant)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'results.json', dict(schema='c3_redid_publisher_pair_coverage_v1',
        role='retrospective_oracle_annotation_audit_only',
        label_status='publisher_first_contact_not_verified_precursor_cues',
        archives_sha256={name: sha256(ROOT/name) for name in
                        ('actions_bboxes.zip', 'person_bboxes.zip', 'interpersonal.zip')},
        contact_receipt_sha256=sha256(ROOT/'download.json'),
        timebase_sha256=sha256(TIMEBASES), locked_test_used=False,
        sources=results,
        summary=dict(sources=len(results), with_both_in_target=sum(r['both']>0 for r in results),
                     with_either_in_target=sum(r['either']>0 for r in results),
                     with_interpersonal_box_in_target=sum(r['interpersonal_box_frames']>0 for r in results),
                     target_frames=sum(r['frames'] for r in results),
                     both_frames=sum(r['both'] for r in results))))
    print(json.dumps(json.loads((out/'results.json').read_text())['summary']), flush=True)


if __name__ == '__main__':
    run()
