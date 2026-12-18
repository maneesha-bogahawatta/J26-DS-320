import pytest

from src import xd_audio_readiness as readiness


def test_audit_keeps_normal_and_single_class_fights_only(monkeypatch, tmp_path):
    monkeypatch.setattr(readiness, 'media_properties', lambda path: (12., 24., 12.))
    positive = 'v=A1234567890__#1_label_B1-0-0'
    entries = {positive: [(156, 192)]}
    fight = readiness.audit_one(tmp_path/f'{positive}.mp4', entries)
    normal = readiness.audit_one(tmp_path/'v=A1234567890__#2_label_A.mp4', entries)
    mixed = readiness.audit_one(tmp_path/'v=A1234567890__#3_label_B1-B6-0.mp4', entries)
    assert fight['publisher_onset_s'] == 6.5
    assert fight['status'] == normal['status'] == 'candidate'
    assert fight['source'] == normal['source'] and fight['domain'] == 'online_source'
    assert mixed['status'] == 'out_of_scope'


def test_audit_excludes_missing_audio_or_invalid_timing(monkeypatch, tmp_path):
    path = tmp_path/'clip_label_B1-0-0.mp4'
    annotations = {path.stem: [(168, 336)]}
    monkeypatch.setattr(readiness, 'media_properties', lambda _: (12., 24., 0.))
    assert readiness.audit_one(path, annotations)['status'] == 'no_audio_stream'
    monkeypatch.setattr(readiness, 'media_properties', lambda _: (12., 24., 12.))
    assert readiness.audit_one(path, annotations)['status'] == 'annotation_beyond_video'
    monkeypatch.setattr(readiness, 'media_properties', lambda _: (12., 25., 12.))
    assert readiness.audit_one(path, annotations)['status'] == 'nonstandard_video_fps'


def test_annotation_reader_rejects_repeated_and_overlapping_intervals(tmp_path):
    annotations = tmp_path/'annotations.txt'
    annotations.write_text('clip_label_B1 10 20 30 40\n', encoding='utf-8')
    assert readiness.annotation_frames(annotations) == {'clip_label_B1': [(10, 20), (30, 40)]}
    annotations.write_text('clip_label_B1 10 20 19 40\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid interval'):
        readiness.annotation_frames(annotations)
