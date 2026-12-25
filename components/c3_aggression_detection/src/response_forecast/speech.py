"""Optional frozen speech features, independently decoded from each bounded prefix.

No model downloads occur at import or in pose-only runs. Audio is always extracted
from the declared recording, preserving PTS and silence gaps. No utterance completed
after a prediction cutoff is used to retrospectively improve its transcript.
"""
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
from src.foundation_io import sha256
from . import SCHEMA, LANGUAGES
from .model import SPEECH_DIM


def audio_prefix(media, start, end, sample_rate=16000):
    if not np.isfinite([start, end]).all() or not 0 <= start < end:
        raise ValueError('Finite past audio bounds required')
    try:
        import av
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError('Install the separate optional speech requirements for audio decoding') from exc
    with av.open(str(media)) as container:
        streams = container.streams.audio
        if not streams:
            return np.zeros(round((end-start)*sample_rate), np.float32), False
        stream = streams[0]
        rate = stream.codec_context.sample_rate
        if not rate:
            raise ValueError('Audio has no declared sample rate')
        native = np.zeros(math.ceil((end-start)*rate), np.float32)
        seen = np.zeros(len(native), bool)
        container.seek(int(max(0., start-.5)*1_000_000), backward=True)
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('Audio timestamps unavailable; synchronization cannot be asserted')
            timestamp = float(frame.pts*frame.time_base)
            if timestamp >= end:
                break
            x = frame.to_ndarray()
            if np.issubdtype(x.dtype, np.integer):
                x = x.astype(np.float32)/max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
            else:
                x = x.astype(np.float32)
            channels = len(frame.layout.channels)
            x = x.mean(0) if frame.format.is_planar else x.reshape(-1, channels).mean(1)
            offset = int(round((timestamp-start)*rate))
            lo, hi = max(0, offset), min(len(native), offset+len(x))
            if hi > lo:
                native[lo:hi] = x[lo-offset:hi-offset]
                seen[lo:hi] = True
        # Crop native audio BEFORE resampling: filter support cannot read future audio.
        divisor = math.gcd(rate, sample_rate)
        wave = resample_poly(native, sample_rate//divisor, rate//divisor).astype(np.float32)
        return wave[:math.ceil((end-start)*sample_rate)], bool(seen.mean() >= .5)


def acoustic_features(wave, sr=16000):
    wave = np.asarray(wave, np.float32)
    if not len(wave) or not np.isfinite(wave).all():
        return np.zeros(12, np.float32)
    wave = wave-wave.mean()
    rms = float(np.sqrt(np.mean(wave**2)))
    zero_crossing = float(np.mean(np.diff(np.signbit(wave)))) if len(wave) > 1 else 0.
    spectrum = np.abs(np.fft.rfft(wave*np.hanning(len(wave))))**2
    frequencies = np.fft.rfftfreq(len(wave), 1/sr)
    power = spectrum.sum()+1e-12
    centroid = float((spectrum*frequencies).sum()/power/sr)
    bandwidth = float(np.sqrt((spectrum*(frequencies-centroid*sr)**2).sum()/power)/sr)
    bands = [float(np.log1p(spectrum[(frequencies >= a) & (frequencies < b)].sum()/len(wave)))
             for a, b in ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8001))]
    return np.asarray([rms, np.max(np.abs(wave)), zero_crossing, centroid, bandwidth,
                       float(np.log1p(np.mean(wave**2))), *bands], np.float32)


class PrefixSpeechEncoder:
    def __init__(self, allow_download=False, language=None):
        if language is not None and language not in LANGUAGES:
            raise ValueError('Supported pilot languages: si, ta, en')
        try:
            import torch
            from faster_whisper import WhisperModel
            from transformers import AutoTokenizer, AutoModel
        except ImportError as exc:
            raise RuntimeError('Speech backend unavailable; install requirements-rcf-speech.txt in an isolated environment') from exc
        self.language = language
        self.asr = WhisperModel('small', device='cpu', compute_type='int8',
                                local_files_only=not allow_download)
        self.tokenizer = AutoTokenizer.from_pretrained('FacebookAI/xlm-roberta-base', local_files_only=not allow_download)
        self.text = AutoModel.from_pretrained('FacebookAI/xlm-roberta-base', local_files_only=not allow_download).cpu().eval()
        for parameter in self.text.parameters():
            parameter.requires_grad_(False)
        self.provenance = dict(asr_model='small', asr_compute='cpu/int8', text_model='FacebookAI/xlm-roberta-base',
            text_revision=getattr(self.text.config, '_commit_hash', None),
            libraries={name: importlib.metadata.version(name) for name in ('faster-whisper', 'transformers', 'av')},
            frozen_encoders=True, transcript_policy='decode each past-only audio prefix independently')

    def encode(self, media, start, end):
        import torch
        result = np.zeros(SPEECH_DIM, np.float32)
        wave, available = audio_prefix(media, start, end)
        if not available or len(wave) < 4000 or np.sqrt(np.mean(wave**2)) < 1e-5:
            return result, False, '', ''
        segments, info = self.asr.transcribe(wave, language=self.language, beam_size=1,
            condition_on_previous_text=False, vad_filter=False)
        segments = list(segments)
        usable = [s for s in segments if s.no_speech_prob < .6 and s.avg_logprob > -1.2]
        text = ' '.join(s.text.strip() for s in usable).strip()
        language = self.language or info.language
        if not text or language not in LANGUAGES:
            return result, False, language or '', text
        tokens = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=256)
        with torch.no_grad():
            hidden = self.text(**tokens).last_hidden_state
            mask = tokens['attention_mask'][..., None]
            embedding = (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        result[:768] = embedding[0].numpy()
        result[768:] = acoustic_features(wave)
        return result, True, language, text


def cache_speech(media, output, start, end, language=None, allow_download=False, encoder=None):
    media = Path(media).resolve(); output = Path(output)
    if output.exists() or not 0 <= start < end:
        raise ValueError('New cache path and increasing nonnegative audio bounds required')
    encoder = encoder or PrefixSpeechEncoder(allow_download, language)
    digest = sha256(media)
    times = np.unique(np.r_[np.arange(start, end, 1.), end])
    features, available, languages, transcripts, starts = [], [], [], [], []
    for t in times:
        begin = max(start, float(t)-6.)
        value, good, lang, words = (encoder.encode(media, begin, float(t)) if t > begin else
                                   (np.zeros(SPEECH_DIM, np.float32), False, '', ''))
        features.append(value); available.append(good); languages.append(lang); transcripts.append(words); starts.append(begin)
    if sha256(media) != digest:
        raise ValueError('Recording changed during audio extraction')
    meta = dict(schema=SCHEMA, source_sha256=digest, media=str(media), bounds_s=[start, end],
                prefix_policy='native_audio_cropped_before_resampling; independent prefix ASR',
                encoder=encoder.provenance)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream, t=times, prefix_start=np.asarray(starts), prefix_end=times,
            features=np.asarray(features, np.float32).reshape(-1, SPEECH_DIM), available=np.asarray(available, bool),
            language=np.asarray(languages), transcript=np.asarray(transcripts), metadata=np.asarray(json.dumps(meta)))
    return meta


def load_speech_cache(path, source_hash):
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != 'metadata'}
        meta = json.loads(str(z['metadata'].item()))
    if meta.get('schema') != SCHEMA or meta.get('source_sha256') != source_hash:
        raise ValueError('Speech cache/recording mismatch')
    n = len(arrays['t'])
    if arrays['features'].shape != (n, SPEECH_DIM) or not np.isfinite(arrays['features']).all():
        raise ValueError('Invalid speech feature arrays')
    if not n or not np.isfinite(arrays['t']).all() or (np.diff(arrays['t']) <= 0).any():
        raise ValueError('Speech timestamps must increase')
    if any(len(arrays[k]) != n for k in ('prefix_start', 'prefix_end', 'available', 'language', 'transcript')):
        raise ValueError('Speech metadata lengths differ')
    if (arrays['prefix_end'] != arrays['t']).any() or (arrays['prefix_start'] > arrays['t']).any():
        raise ValueError('Speech prefix extends beyond its cutoff')
    if not np.isfinite(arrays['prefix_start']).all() or (arrays['prefix_start'] < 0).any():
        raise ValueError('Invalid speech prefix start')
    if (arrays['t']-arrays['prefix_start'] > 6.000001).any() or not meta.get('encoder', {}).get('frozen_encoders'):
        raise ValueError('Speech cache does not satisfy the frozen six-second prefix contract')
    return arrays
