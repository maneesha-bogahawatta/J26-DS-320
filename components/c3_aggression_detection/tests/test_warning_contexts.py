import unittest
from src.evaluate_warning_contexts import onset_context, summarize_contexts


class WarningContextTests(unittest.TestCase):
    def row(self, t, valid=True, alert=False, candidate=True):
        return dict(t_s=t, valid_pose=valid, alert_emitted=alert,
            candidate_status='WEAK_ONSET_WITHIN_3S_ALERT' if candidate else 'BELOW_SELECTED_THRESHOLDS')

    def test_lead_metrics_separate_candidates_notifications_and_post_contact(self):
        event = onset_context(10., [self.row(7.), self.row(8.), self.row(9., alert=True), self.row(10., alert=True)], 6., 12.)
        self.assertEqual(event['candidate_recall_at_lead'], {'1':True,'2':True,'3':True})
        self.assertEqual(event['notification_recall_at_lead'], {'1':True,'2':False,'3':False})
        self.assertEqual(event['candidate_lead_s'], 3.)
        self.assertEqual(event['notified_lead_s'], 1.)
        self.assertEqual(event['candidate_to_notification_lead_difference_s'], 2.)
        self.assertFalse(event['onset_is_verified_contact'])

    def test_missing_pose_remains_undetected_in_denominator(self):
        missing = onset_context(10., [self.row(8., valid=False, alert=True)], 7., 11.)
        hit = onset_context(10., [self.row(8., alert=True)], 7., 11.)
        report = summarize_contexts([missing, hit])
        self.assertEqual(report['contexts'], 2)
        self.assertEqual(report['notification_recall_at_lead']['2'], .5)
        self.assertFalse(missing['notification_detected'])

    def test_empty_uncovered_and_only_late_contexts_are_explicit(self):
        self.assertIsNone(onset_context(10., [], 0., 5.))
        self.assertIsNone(summarize_contexts([])['notification_recall_at_lead']['1'])
        late = onset_context(10., [self.row(10., alert=True)], 9., 11.)
        self.assertFalse(late['notification_detected'])
        self.assertFalse(late['full_three_second_preonset_context'])
        self.assertEqual(summarize_contexts([late])['one_to_three_second_check']['status'], 'no_eligible_contexts')

    def test_candidate_state_does_not_count_as_issued_warning(self):
        records = [self.row(6., alert=True), self.row(8.), self.row(9.8, alert=True), self.row(10., alert=True)]
        report = summarize_contexts([onset_context(10., records, 6., 11.)])
        self.assertEqual(report['candidate_recall_at_lead']['1'], 1.)
        self.assertEqual(report['one_to_three_second_check'], dict(status='no_warnings_in_target_band',
            eligible_contexts=1, warned_contexts=0, missed_contexts=1, recall=0.))
        self.assertEqual(report['notification_timing_counts'], dict(more_than_three_s_before=1,
            one_to_three_s_before=0, under_one_s_before=1, at_or_after_onset=1))

    def test_rounded_source_timestamp_does_not_drop_the_three_second_boundary(self):
        event = onset_context(10.0000004, [self.row(7., alert=True)], 7., 12.)
        report = summarize_contexts([event])
        self.assertEqual(report['one_to_three_second_check']['warned_contexts'], 1)
        self.assertEqual(report['notification_timing_counts']['more_than_three_s_before'], 0)


if __name__ == '__main__': unittest.main()
