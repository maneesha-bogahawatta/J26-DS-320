import pytest
import torch
import json
from types import SimpleNamespace

from src import prepare_behave_transfer
from src.prepare_behave_transfer import fight_episodes, negative_eligible, parse_markup
from src.vjepa_contact_probe import domain_balanced_weights


def test_publisher_markup_handles_extra_delimiters_and_rejects_reversed_intervals():
    rows, rejected = parse_markup('ID1 ID2 Start End Label\n'
        '[1] [0];41899;41999; ;Fight\n'
        '[1,2][0];41999;42050;Fight\n'
        '[0];500;499;InGroup\n'
        '[0];45000;45300;Approach // comment\n')
    assert fight_episodes(rows) == [[41899, 42050]]
    assert len(rejected) == 1
    assert rows[-1]['label'] == 'Approach'
    assert not negative_eligible(41700, 41800, fight_episodes(rows))
    assert not negative_eligible(42000, 42300, fight_episodes(rows))
    assert negative_eligible(45000, 45200, fight_episodes(rows))


def test_auxiliary_weight_share_preserves_class_balance_and_original_source_ratios():
    weights = torch.tensor([.1, .2, .2, .1, .2, .2])
    targets = torch.tensor([0., 0., 0., 1., 1., 1.])
    groups = ['a', 'b', 'aux', 'a', 'b', 'aux']
    result = domain_balanced_weights(weights, targets, groups, 'aux', .25)
    for label, aux_index in ((0, 2), (1, 5)):
        mask = targets == label
        assert result[mask].sum().item() == pytest.approx(.5)
        assert result[aux_index].item() == pytest.approx(.125)
    assert (result[0]/result[1]).item() == pytest.approx(.5)
    assert (result[3]/result[4]).item() == pytest.approx(.5)
    with pytest.raises(ValueError):
        domain_balanced_weights(weights, targets, groups, 'absent', .25)
    with pytest.raises(ValueError):
        domain_balanced_weights(weights, targets, groups, 'aux', 1.)


def test_transfer_export_excludes_bad_timeline_and_never_creates_verified_labels(tmp_path, monkeypatch):
    raw = tmp_path/'raw'
    raw.mkdir()
    for name in ('index.html', *prepare_behave_transfer.FILES):
        (raw/name).write_bytes(b'publisher fixture')
    (raw/'markup.txt').write_text('ID1 ID2 Start End Label\n'
        '[1];10;1000;InGroup\n[1][2];41899;41999;Fight\n'
        '[1][2];60423;60691;Fight\n')

    class Capture:
        def __init__(self, path):
            self.bad = path.endswith('59800-66750.avi')
            self.first, self.last = map(int, path.rsplit('\\', 1)[-1].removesuffix('.avi').split('-'))

        def get(self, field):
            if field == prepare_behave_transfer.cv2.CAP_PROP_FPS:
                return 25.
            return self.last-self.first+1+(459 if self.bad else 0)

        def release(self):
            pass

    def archive(root, roles, source, entry, arrays, metadata, records):
        assert all(records[i]['t_s'] < records[i+1]['t_s'] for i in range(len(records)-1))
        (root/(source['video_id']+'.npz')).write_bytes(b'causal archive fixture')

    monkeypatch.setattr(prepare_behave_transfer.cv2, 'VideoCapture', Capture)
    monkeypatch.setattr(prepare_behave_transfer, 'archive_context', archive)
    prepare_behave_transfer.prepare(SimpleNamespace(out=tmp_path))
    manifest = json.loads((tmp_path/'inputs/benchmark.json').read_text())
    plan = json.loads((tmp_path/'sampling_plan.json').read_text())
    assert plan['rejected_media'][0]['file'] == '59800-66750.avi'
    assert len(manifest['contexts']) == 2
    for context in manifest['contexts']:
        assert context['role'] == 'fit' and context['group'] == prepare_behave_transfer.GROUP
        assert context['label_status'] == 'weak_activity_proxy'
        assert context['source_file'] != '59800-66750.avi'
        if context['onset'] is not None:
            assert all(record['t_s'] < context['onset'] for record in context['records'])
            assert all(1.1 <= context['onset']-record['t_s'] <= 2.9
                for record in context['records'] if record['train_target'] == 1)
