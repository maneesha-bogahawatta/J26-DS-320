import numpy as np

from src import scene_relative_rgb as subject


def test_future_embeddings_cannot_change_past_features(monkeypatch):
    values=np.array([[1.,0.],[2.,1.],[3.,1.],[100.,100.]],np.float32)
    context=dict(video_id='example',records=[dict(t_s=float(i),segment_id=0) for i in range(4)])
    monkeypatch.setattr(subject,'load_features',lambda *_:(np.arange(4),values))
    _,before=subject.relative_features(context,None,None)
    values[-1]=[-100.,-100.]
    _,after=subject.relative_features(context,None,None)
    np.testing.assert_array_equal(before[:3],after[:3])


def test_scene_change_discards_running_baseline(monkeypatch):
    values=np.array([[1.,0.],[2.,1.],[3.,1.]],np.float32)
    context=dict(video_id='example',records=[dict(t_s=float(i),segment_id=int(i==2)) for i in range(3)])
    monkeypatch.setattr(subject,'load_features',lambda *_:(np.arange(3),values))
    _,features=subject.relative_features(context,None,None)
    np.testing.assert_array_equal(features[-1],np.zeros(features.shape[1]))
