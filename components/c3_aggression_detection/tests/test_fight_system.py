from statistics import mean

import numpy as np

from src.fight_system_data import active_fit_indices
from src.fight_system_policy import active_summary, fuse_scores, issue, select_policy, within_source_onset_ranking


def test_active_training_only_samples_publisher_fight_windows_away_from_edges():
    times = [1., 2., 2.5, 2.7, 3.2, 3.8, 4., 5.]
    records = [{'t_s': timestamp} for timestamp in times]
    clips = [np.arange(8)]*len(times)
    clips[3] = None
    assert active_fit_indices(records, clips, [(2., 4.)]) == {2, 4, 5}


def test_score_fusion_uses_available_branch_and_matches_reference_threshold():
    branches = [[[.6, None, None]], [[None, .8, None]]]
    assert fuse_scores(branches, [.6, .8], mean) == [[.5, .5, None]]
    assert fuse_scores(branches, [.6, 1.000001], mean) == [[.5, None, None]]


def test_active_notifications_count_events_once_and_keep_late_alerts_off_target():
    context = {'video_id': 'clip', 'intervals': [[1., 3.], [5., 6.]]}
    records = [dict(t_s=timestamp, alert_emitted=emitted) for timestamp, emitted in
        [(1., True), (2., True), (3., True), (4., False), (5.5, False)]]
    result = active_summary([(context, records)])
    assert result['eligible_events'] == 2
    assert result['detected_events'] == 1
    assert result['duplicate_notifications'] == 1
    assert result['off_target_notifications'] == 1


def test_active_policy_cannot_exceed_no_fight_notification_budget():
    def context(key, intervals):
        return dict(video_id=key, intervals=intervals, records=[dict(t_s=t, segment_id=0) for t in (.4, .8, 1.2)])

    positive, negative = context('fight', [[1., 2.]]), context('normal', [])
    objective, report = select_policy([positive, negative], [[.8]*3, [.65]*3],
        dict(off_target_notifications=0, no_fight_notifications=0), active_summary, 'detected_events', active=True)
    assert .65 < objective[-1] <= .8
    assert report['detected_events'] == 1 and report['off_target_notifications'] == 0
    alert = issue([positive], [[.8]*3], objective[-1], active=True)[0][1][-1]
    assert alert['candidate_status'] == 'WEAK_ACTIVE_FIGHT_ALERT' and alert['alert_emitted']


def test_within_source_ranking_excludes_post_onset_and_counts_missing_contexts():
    contexts = [dict(video_id=key, onset=5., records=[dict(t_s=t) for t in (1., 2., 3., 5.)])
        for key in ('observed', 'missing_early')]
    report = within_source_onset_ranking(contexts, [[.4, .4, .9, 1.], [None, .5, .6, .8]])
    assert report['eligible_contexts'] == 2
    assert report['scored_contexts'] == 1
    assert report['equal_source_pair_auroc'] == .75
