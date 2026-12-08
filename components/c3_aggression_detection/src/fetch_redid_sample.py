"""Fetch an auditable subset of the official Re-DID video ZIP using HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import io
from pathlib import Path
import re
import shutil
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32

from src.foundation_io import sha256, write_json


VIDEO_URL = 'https://loki.disi.unitn.it/~ReDID/REDID_small/fights/ReDIDvideos.zip'
ANNOTATION_URL = 'https://loki.disi.unitn.it/~ReDID/REDID_small/fights/actions_bboxes.zip'


def annotations(path):
    videos = {}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not re.fullmatch(r'pos_\d{3}_small_act\.txt', Path(name).name):
                continue
            ranges = []
            for line in archive.read(name).decode('ascii').splitlines():
                start, end, _, label, _ = line.split()
                if label == 'separating':
                    continue
                if label != 'fight' or int(start) < 0 or int(end) <= int(start):
                    raise ValueError(f'Unexpected annotation in {name}')
                ranges.append((int(start), int(end)))
            if not ranges:
                raise ValueError(f'Missing fight intervals in {name}')
            videos[Path(name).stem.removesuffix('_act')] = sorted(ranges)
    if len(videos) != 30:
        raise ValueError('Expected the 30 official Re-DID fight annotations')
    return videos


class RemoteDirectory(io.RawIOBase):
    def __init__(self, data, total):
        self.data = data
        self.total = total
        self.position = 0

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.total)[whence]+offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        start = self.position-(self.total-len(self.data))
        if start < 0:
            raise ValueError('ZIP directory is larger than the fetched suffix')
        result = self.data[start:] if size < 0 else self.data[start:start+size]
        self.position += len(result)
        return result


def fetch_range(value, etag=None):
    headers = {'Range': f'bytes={value}'}
    if etag:
        headers['If-Range'] = etag
    with urlopen(Request(VIDEO_URL, headers=headers), timeout=60) as response:
        bounds = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
        if response.status != 206 or not bounds or (etag and response.headers.get('ETag') != etag):
            raise ValueError('Publisher changed the archive or refused byte ranges')
        lo, hi, total = map(int, bounds.groups())
        data = response.read(hi-lo+2)
        if len(data) != hi-lo+1:
            raise ValueError('Incomplete archive range')
        return data, lo, hi, total, response.headers.get('ETag')


def existing_media_crc(path):
    crc, length = 0, 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            crc = crc32(block, crc)
            length += len(block)
    return crc, length


def fetch_member(member, tail, total, etag, target):
    from copy import copy

    first = member.header_offset
    # Read the local header so long ZIP metadata fields cannot truncate a member.
    header, _, _, _, _ = fetch_range(f'{first}-{first+29}', etag)
    if header[:4] != b'PK\x03\x04':
        raise ValueError('Expected an official ZIP local file header')
    header_size = 30+int.from_bytes(header[26:28], 'little')+int.from_bytes(header[28:30], 'little')
    size = header_size+member.compress_size
    partial = target.with_suffix('.zip.part')
    cursor = partial.stat().st_size if partial.exists() else 0
    if cursor > size:
        raise ValueError(f'Partial official ZIP member exceeds its expected size: {partial}')
    with partial.open('ab') as sink:
        while cursor < size:
            end = min(size, cursor+8*1024*1024)-1
            for attempt in range(3):
                try:
                    data, lo, hi, listed_total, _ = fetch_range(f'{first+cursor}-{first+end}', etag)
                    break
                except (OSError, URLError, IncompleteRead) as error:
                    if attempt == 2:
                        raise RuntimeError(f'Official ZIP range stalled for {member.filename}') from error
                    time.sleep(2*(attempt+1))
            if (lo, hi, listed_total) != (first+cursor, first+end, total):
                raise ValueError('ZIP range differs from the official archive')
            sink.write(data)
            sink.flush()
            cursor = end+1
    work = target.with_suffix('.avi.part')
    archive = ZipFile(RemoteDirectory(tail, total))
    with partial.open('rb') as raw, work.open('wb') as sink:
        try:
            info = copy(member)
            info.header_offset = 0
            info._end_offset = size
            archive.fp = raw
            with archive.open(info) as movie:
                shutil.copyfileobj(movie, sink, 1024*1024)
        finally:
            archive.close()
    work.rename(target)
    partial.unlink()


def fetch(archive_path, out, count, *, all_clips=False, reuse=None, workers=4):
    rows = annotations(archive_path)
    tail, _, high, total, etag = fetch_range('-65536')
    if high != total-1 or not etag:
        raise ValueError('Expected an identifiable official ZIP suffix')
    with ZipFile(RemoteDirectory(tail, total)) as archive:
        members = sorted((m for m in archive.infolist() if Path(m.filename).stem in rows),
            key=lambda m: m.header_offset)
    if {Path(item.filename).stem for item in members} != set(rows) or len(members) != len(rows):
        raise ValueError('Published media and annotations do not have the same 30 fight sources')
    # Select before any model is run. 110 frames is a pre-download size screen;
    # the benchmark separately checks actual media FPS and window eligibility.
    selected = (sorted(members, key=lambda m: (-m.compress_size, m.filename)) if all_clips else
        sorted((m for m in members if rows[Path(m.filename).stem][0][0] >= 110),
            key=lambda m: (m.compress_size, m.filename))[:count])
    out.mkdir(parents=True, exist_ok=True)

    def get(member):
        target = out/Path(member.filename).name
        previous = reuse/target.name if reuse else None
        if not target.exists() and previous and previous.is_file():
            if existing_media_crc(previous) != (member.CRC, member.file_size):
                raise ValueError(f'Prior local video differs from the publisher archive: {previous}')
            with previous.open('rb') as source, target.open('xb') as sink:
                shutil.copyfileobj(source, sink, 1024*1024)
        if not target.exists():
            fetch_member(member, tail, total, etag, target)
        elif existing_media_crc(target) != (member.CRC, member.file_size):
            raise ValueError(f'Existing video differs from publisher archive: {target}')
        print(f'Verified {target.name}', flush=True)
        return dict(file=target.name, sha256=sha256(target), first_contact_frame=rows[target.stem][0][0])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = sorted(pool.map(get, selected), key=lambda item: item['file'])
    write_json(out/'download.json', dict(video_url=VIDEO_URL, annotation_url=ANNOTATION_URL, archive_etag=etag,
        video_zip_bytes=total, annotation_sha256=sha256(archive_path), members=results,
        selection='All 30 official fight recordings' if all_clips else
        'Smallest compressed members among fight files with first annotation frame >= 110'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=8, choices=range(1, 31), metavar='1..30')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--reuse', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4, metavar='1..8')
    args = parser.parse_args()
    fetch(args.annotations, args.output, args.count, all_clips=args.all, reuse=args.reuse, workers=args.workers)
