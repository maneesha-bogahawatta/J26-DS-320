import numpy as np

from src import cpu_early_fusion


def test_missing_past_and_pose_are_explicit_and_frames_never_cross_scene(monkeypatch):
    indices = np.arange(3)
    values = np.array([[1., 2.], [3., 4.], [5., 8.]], np.float32)
    context = dict(records=[dict(t_s=0., segment_id=0, score=.2),
        dict(t_s=1.2, segment_id=0, score=None), dict(t_s=2.4, segment_id=1, score=.7)])
    monkeypatch.setattr(cpu_early_fusion, 'load_features', lambda *args: (indices, values))
    chosen, features = cpu_early_fusion.features_for(context, None, None, pose=True)
    assert chosen.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(features[:, :2], values)
    np.testing.assert_allclose(features[1, 2:4], (values[1]-values[0])/1.2)
    np.testing.assert_array_equal(features[:, 4], [0., 1., 0.])
    np.testing.assert_array_equal(features[2, 2:4], [0., 0.])
    assert features[1, -3] == 0. and features[1, -2] == 0. and features[1, -1] == 0.
