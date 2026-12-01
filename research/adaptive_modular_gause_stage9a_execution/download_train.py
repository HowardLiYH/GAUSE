"""Download the pinned official archive outside Git; verify its published LFS hash."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parents[2] / '.gause-stage9a-cache'
REV = 'b518a845a98f1c913497ab98a19727cb65b74e65'
URL = f'https://huggingface.co/datasets/elvishelvis6/CLEAR-Continual_Learning_Benchmark/resolve/{REV}/clear10-train.zip'
EXPECTED_SIZE = 3100169378
EXPECTED_SHA = '125c35d3a4f5aa5bb9b7f63b3f61a137aec3e0f66b6768465c4eed110603fb4f'


def main():
    CACHE.mkdir(exist_ok=True)
    final = CACHE / 'clear10-train.zip'
    partial = CACHE / 'clear10-train.zip.part'
    digest = hashlib.sha256()
    size = 0
    if final.exists():
        with final.open('rb') as f:
            for data in iter(lambda: f.read(8*1024**2), b''):
                digest.update(data)
                size += len(data)
    else:
        request = urllib.request.Request(URL + '?download=true', headers={'User-Agent': 'GAUSE-Stage9A-intake/1'})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as f:
            if response.status != 200:
                raise RuntimeError('Full archive HTTP response required')
            milestone = 0
            while data := response.read(8*1024**2):
                f.write(data)
                digest.update(data)
                size += len(data)
                if size > EXPECTED_SIZE:
                    raise RuntimeError('Archive exceeds pinned length')
                if size // (128*1024**2) > milestone:
                    milestone = size // (128*1024**2)
                    print(f'Downloaded {size/1024**2:.0f} / {EXPECTED_SIZE/1024**2:.0f} MiB', flush=True)
    record = dict(url=URL, revision=REV, bytes=size, sha256=digest.hexdigest(),
                  expected_bytes=EXPECTED_SIZE, expected_sha256=EXPECTED_SHA)
    record['passed'] = size == EXPECTED_SIZE and digest.hexdigest() == EXPECTED_SHA
    (ROOT/'intake/train_archive.json').write_text(json.dumps(record, indent=2)+'\n')
    if not record['passed']:
        raise RuntimeError('Pinned archive identity gate failed')
    if partial.exists() and not final.exists():
        partial.rename(final)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
