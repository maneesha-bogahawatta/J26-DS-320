"""Local-only worker for the pinned encoder. Run by filename to isolate the upstream src package."""
import argparse
import contextlib
from pathlib import Path
import sys
import time
import numpy as np
import torch

SHAPE=(8,128,171,3)


def run(args):
    # Local child communicates only with its parent, no HTTP endpoint.
    sys.path.insert(0,str(Path(__file__).parent))
    import vjepa21_extract as original
    base=Path('outputs/first_contact_full_v1')
    torch.set_num_threads(args.threads)
    encoder,processor=original.load_encoder(base/'meta_vjepa2',base/'vjepa21_encoder_range.safetensors','cpu',128)
    if args.int8:
        encoder=torch.ao.quantization.quantize_dynamic(encoder,{torch.nn.Linear},dtype=torch.qint8)
    stream=sys.__stdout__.buffer
    width=encoder.embed_dim
    stream.write(int(width).to_bytes(4,'little'))
    stream.flush()
    with torch.inference_mode():
        while True:
            raw=sys.stdin.buffer.read(int(np.prod(SHAPE)))
            if not raw:
                return
            frames=np.frombuffer(raw,np.uint8).reshape(SHAPE).copy()
            clip=processor(frames)[0].unsqueeze(0)
            features=encoder(clip).float().mean(dim=1).cpu().numpy()
            if features.shape!=(1,width) or not np.isfinite(features).all():
                raise ValueError('Corrupt embedding')
            stream.write(features.astype('<f4').tobytes())
            stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--int8',action='store_true')
    p.add_argument('--threads',type=int,choices=range(1,9),default=4)
    with contextlib.redirect_stdout(sys.stderr):
        run(p.parse_args())
