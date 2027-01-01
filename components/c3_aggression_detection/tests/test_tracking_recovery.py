from types import SimpleNamespace

import cv2
import numpy as np
import ultralytics

from src.foundation_io import sha256
from src.pose_sequences import extract_video, load_cache
from src.rebuild_interaction_tracking import coverage


def test_detector_settings_reach_tracker_and_separate_caches(tmp_path, monkeypatch):
    calls = []
    source = tmp_path/'fixture.avi'
    source.write_bytes(b'source fingerprint')
    weights = tmp_path/'fixture.pt'
    weights.write_bytes(b'weights fingerprint')
    class Capture:
        def __init__(self, path):
            self.position = 0
        def isOpened(self):
            return True
        def get(self, key):
            return {cv2.CAP_PROP_FPS:15,cv2.CAP_PROP_FRAME_COUNT:2,
                    cv2.CAP_PROP_FRAME_WIDTH:64,cv2.CAP_PROP_FRAME_HEIGHT:64}[key]
        def set(self, key, value):
            self.position = int(value)
        def read(self):
            self.position += 1
            return True,np.zeros((64,64,3),np.uint8)
        def release(self):
            pass
    class Detector:
        def __init__(self, path):
            pass
        def track(self, frame, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(boxes=None,keypoints=None)]
    monkeypatch.setattr(cv2,'VideoCapture',Capture)
    monkeypatch.setattr(ultralytics,'YOLO',Detector)
    row=dict(video_id='fixture',video=str(source),content_sha256=sha256(source))
    original,_=extract_video(row,tmp_path/'cache',weights=weights)
    changed,metadata=extract_video(row,tmp_path/'cache',weights=weights,detection_confidence=.1,image_size=960)
    assert original != changed
    assert calls[0]['conf']==.25 and calls[0]['imgsz']==640
    assert calls[-1]['conf']==.1 and calls[-1]['imgsz']==960
    assert metadata['detector']==dict(confidence=.1,image_size=960)
    count=len(calls)
    again,_=extract_video(row,tmp_path/'cache',weights=weights,detection_confidence=.1,image_size=960)
    assert again==changed and len(calls)==count
    arrays,_=load_cache(changed)
    assert len(arrays['track_ids'])==0


def test_two_person_coverage_counts_only_observed_interval():
    arrays=dict(t=np.array([0.,1.,2.,3.,4.]),frame_offsets=np.array([0,0,1,3,6,6]),
                scene_cut=np.zeros(5,bool))
    result=coverage(arrays,4.)
    assert result['frames']==3 and result['two_tracked_frames']==2
    assert result['tracked_observations']==6
