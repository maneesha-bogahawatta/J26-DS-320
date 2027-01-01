"""Join the downloaded range files only when their sizes and archive MD5 match."""
from src.bus_frames import D, ARCH, MD5, SIZE
import hashlib
import time
import shutil


def assemble():
    parts = [(D/'bus.part',50000000)] + [(D/f'part-{i}',min(25000000,SIZE-i*25000000)) for i in range(2,18)]
    for _ in range(240):
        if ARCH.exists():
            return
        if all(p.exists() and p.stat().st_size>=n for p,n in parts):
            break
        time.sleep(5)
    else:
        raise TimeoutError('Range files incomplete')
    target=D/'assembled.tmp'
    with target.open('wb') as out:
        for p,n in parts:
            with p.open('rb') as src:
                out.write(src.read(n))
    with target.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!=MD5:
            raise ValueError('MD5 mismatch')
    if not ARCH.exists():
        target.rename(ARCH)
    print('Verified',MD5,flush=True)


if __name__=='__main__':
    assemble()
