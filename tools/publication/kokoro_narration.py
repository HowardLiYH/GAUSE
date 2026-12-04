"""Pinned local CPU narration for the presentation renderer."""
import hashlib
from functools import lru_cache
from pathlib import Path

REPO = 'hexgrad/Kokoro-82M'
REVISION = 'f3ff3571791e39611d31c381e3a41a3af07b4987'
VOICE = 'am_michael'
VOICE_SHA = '9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37'


@lru_cache(None)
def engine():
    import torch
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline
    torch.set_num_threads(2)
    torch.manual_seed(0)
    fetch = lambda f: hf_hub_download(REPO, f, revision=REVISION)
    config, weights, voice = fetch('config.json'), fetch('kokoro-v1_0.pth'), fetch(f'voices/{VOICE}.pt')
    assert hashlib.sha256(Path(voice).read_bytes()).hexdigest() == VOICE_SHA
    model = KModel(repo_id=REPO, config=config, model=weights).to('cpu').eval()
    return KPipeline(lang_code='a', model=model, repo_id=REPO, device='cpu'), torch.load(voice, map_location='cpu', weights_only=True)


def synthesize(text, path, speed):
    import numpy as np
    import soundfile as sf
    import torch
    pipeline, voice = engine()
    with torch.inference_mode():
        chunks = list(pipeline(text, voice=voice, speed=speed))
    assert chunks and all('❓' not in c.phonemes for c in chunks), 'Unrecognized pronunciation'
    audio = np.concatenate([c.audio.detach().cpu().numpy() for c in chunks])
    assert np.isfinite(audio).all() and len(audio) > 0
    sf.write(path, audio, 24000, subtype='PCM_16')
