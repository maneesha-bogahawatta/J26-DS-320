import struct

import numpy as np
import pytest

from src import batch_contact_annotations as annotations
from src.redid_timebases import avi_timebase


def test_publication_avi_header_preserves_exact_fractional_framerate():
    def chunk(kind, contents):
        return struct.pack('<4sI', kind, len(contents))+contents+(b'\x00' if len(contents)%2 else b'')

    video = bytearray(56)
    video[:4] = b'vids'
    struct.pack_into('<4I', video, 20, 1001, 30000, 0, 1200)
    track = chunk(b'LIST', b'strl'+chunk(b'strh', video))
    avi = chunk(b'RIFF', b'AVI '+chunk(b'LIST', b'hdrl'+track))
    assert avi_timebase(avi) == dict(fps_numerator=30000, fps_denominator=1001, frame_count=1200)
    with pytest.raises(ValueError, match='one AVI video'):
        avi_timebase(avi[:24])


def test_bounded_proposals_drop_future_and_cross_boundary_support():
    v4_alerts = [dict(evidence_start_s=start, alert_s=alert) for start, alert in
        [(1.9, 2.3), (2.0, 2.5), (3.2, 3.1), (3.8, 4.0)]]
    assert annotations.bounded_alerts(v4_alerts, 2., 4.) == [v4_alerts[1]]


def test_pose_replay_excludes_imputed_joints_and_contact_frame(monkeypatch):
    calls = []

    class Detector:
        def __init__(self):
            self.gate = type('Gate', (), {'alerts': []})()
            self.pair_samples = 0

        def update(self, people, t, scene_cut):
            calls.append((people, t, scene_cut))

    monkeypatch.setattr(annotations, 'CausalPoseV4', Detector)
    arrays = dict(t=np.array([1., 2., 3.]), frame_offsets=np.array([0, 1, 2, 3]),
        track_ids=np.array([5, 8, 10]), boxes=np.tile([0., 0., 40., 60.], (3, 1)),
        raw_keypoints=np.ones((3, 17, 3)), raw_confidence=np.ones((3, 17)),
        observed=np.tile([True, False]+[True]*15, (3, 1)), scene_cut=np.array([False, True, False]))
    result = annotations.scan_cache(arrays, 2., 3.)
    assert result['sampled_frames'] == len(calls) == 1
    people, timestamp, reset = calls[0]
    assert timestamp == 2. and reset and people[0]['id'] == 8
    assert people[0]['conf'][1] == 0. and people[0]['conf'][2] == 1.
