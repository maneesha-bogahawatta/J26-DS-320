from zipfile import ZIP_DEFLATED, ZipFile

from src import fetch_redid_sample


def test_member_download_resumes_and_crc_checks_before_publishing(tmp_path, monkeypatch):
    zip_path = tmp_path/'published.zip'
    payload = bytes(range(256))*128
    with ZipFile(zip_path, 'w', compression=ZIP_DEFLATED) as archive:
        archive.writestr('vids/pos_001_small.avi', payload)
    with ZipFile(zip_path) as archive:
        member = archive.infolist()[0]
    original = zip_path.read_bytes()
    expected_tag = 'published-v1'
    target = tmp_path/'pos_001_small.avi'
    prefix = target.with_suffix('.zip.part')
    resume_at = 52
    prefix.write_bytes(original[:resume_at])
    requests = []

    def range_response(request, tag):
        assert tag == expected_tag
        lo, hi = (int(chunk) for chunk in request.split('-'))
        requests.append(lo)
        return original[lo:hi+1], lo, hi, len(original), tag

    monkeypatch.setattr(fetch_redid_sample, 'fetch_range', range_response)
    fetch_redid_sample.fetch_member(member, original, len(original), expected_tag, target)
    assert requests == [0, resume_at]
    assert target.read_bytes() == payload and not prefix.exists()
    assert fetch_redid_sample.existing_media_crc(target) == (member.CRC, member.file_size)
