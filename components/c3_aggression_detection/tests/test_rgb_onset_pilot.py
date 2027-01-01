import numpy as np

from src.kinematic_model import FEATURE_DIM
from src.rgb_onset_features import CLIP_FRAMES, RGB_DIM, clip_frame_indices, clip_plan
from src.rgb_onset_pilot import modality_timeline, sampled_fit_indices


def test_rgb_clip_ends_at_cutoff_and_cannot_cross_scene_reset():
    previous, current = clip_plan(
        {'segment_id': [0, 0, 1, 1], 'frame_index': [30, 60, 61, 72]},
        {'source_fps': 30.},
        [{'source_frame_number': 60, 'segment_id': 0}, {'source_frame_number': 72, 'segment_id': 1}],
    )
    assert len(previous) == CLIP_FRAMES
    assert previous[-1] == 60 and previous[0] >= 30 and np.all(np.diff(previous) > 0)
    assert current is None
    assert clip_frame_indices(25, 0, 30.) is None


def test_rgb_and_fusion_can_score_a_frame_without_pose():
    rgb = np.ones(RGB_DIM, dtype=np.float32)
    record = dict(t_s=3., source_frame_number=90, segment_id=0, valid_pose=False, rgb=rgb)
    context = {'records': [record]}
    assert not modality_timeline([context], 'pose')[0]['records'][0]['valid_pose']
    assert modality_timeline([context], 'rgb')[0]['records'][0]['valid_pose']
    fused = modality_timeline([context], 'rgb_pose')[0]['records'][0]
    assert fused['valid_pose']
    np.testing.assert_array_equal(fused['features'][:RGB_DIM], rgb)
    np.testing.assert_array_equal(fused['features'][RGB_DIM:], np.zeros(FEATURE_DIM+2))


def test_fit_sampling_keeps_both_target_classes_and_excludes_post_onset():
    source = {'intervals': '[[10, 11]]', 'duration_s': '12'}
    times = [5., 6., 8., 8.5, 9.8, 10., 11.]
    records = [dict(t_s=t) for t in times]
    assert sampled_fit_indices(source, records, [np.arange(CLIP_FRAMES)]*len(records)) == {0, 1, 2, 3}
