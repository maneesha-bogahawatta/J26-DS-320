"""Read official AVI timebases from ZIP byte ranges without downloading the footage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

from src.fetch_redid_sample import RemoteDirectory, VIDEO_URL, fetch_range
from src.foundation_io import write_json


def riff_chunks(data, start, stop):
    while start+8 <= min(len(data), stop):
        code, length = struct.unpack_from('<4sI', data, start)
        yield code, start+8, min(start+8+length, stop)
        start += 8+length+(length % 2)


def avi_timebase(data):
    if data[:4] != b'RIFF' or data[8:12] != b'AVI ':
        raise ValueError('Expected an AVI file')
    video_streams = []
    for kind, start, end in riff_chunks(data, 12, len(data)):
        if kind != b'LIST' or data[start:start+4] != b'hdrl':
            continue
        for kind2, a, b in riff_chunks(data, start+4, end):
            if kind2 != b'LIST' or data[a:a+4] != b'strl':
                continue
            for kind3, c, d in riff_chunks(data, a+4, b):
                if kind3 == b'strh' and data[c:c+4] == b'vids' and c+36 <= min(len(data), d):
                    scale, rate, first_frame, frames = struct.unpack_from('<4I', data, c+20)
                    if scale <= 0 or rate <= 0 or frames <= 0 or first_frame != 0:
                        raise ValueError('Invalid or unsupported video stream timebase')
                    video_streams.append(dict(fps_numerator=rate, fps_denominator=scale, frame_count=frames))
    if len(video_streams) != 1:
        raise ValueError('Expected exactly one AVI video stream')
    return video_streams[0]


def read_timebases(out):
    suffix, _, high, total, etag = fetch_range('-65536')
    if high != total-1 or not etag:
        raise ValueError('Expected an identified official ZIP directory')
    with ZipFile(RemoteDirectory(suffix, total)) as archive:
        members = [item for item in archive.infolist() if item.filename.endswith('.avi')]
    if len(members) != 30:
        raise ValueError('Expected all 30 Re-DID fight videos')

    def read_member(item):
        first = item.header_offset
        last = min(first+131071, total-1)
        prefix, lo, hi, expected_total, _ = fetch_range(f'{first}-{last}', etag)
        if (lo, hi, expected_total) != (first, last, total) or prefix[:4] != b'PK\x03\x04':
            raise ValueError('Video header byte range is inconsistent with the publisher ZIP')
        name_len, extra_len = struct.unpack_from('<HH', prefix, 26)
        if prefix[30:30+name_len].decode() != item.filename:
            raise ValueError('ZIP local video name differs from its directory entry')
        offset = 30+name_len+extra_len
        packed = prefix[offset:offset+item.compress_size]
        if item.compress_type == ZIP_DEFLATED:
            raw = zlib.decompressobj(-zlib.MAX_WBITS).decompress(packed, 65536)
        elif item.compress_type == ZIP_STORED:
            raw = packed[:65536]
        else:
            raise ValueError('Unsupported publisher ZIP member compression')
        key = Path(item.filename).stem
        print(f'Read timebase {key}', flush=True)
        return key, dict(avi_timebase(raw), zip_crc32=f'{item.CRC:08x}')

    with ThreadPoolExecutor(max_workers=6) as pool:
        timebases = dict(pool.map(read_member, members))
    write_json(out, dict(source_url=VIDEO_URL, archive_etag=etag, archive_bytes=total, timebases=timebases))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    read_timebases(parser.parse_args().out)
