"""Read-only presentation/preservation checks. Does not import any learner."""
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
mapping = json.loads((HERE / 'preservation.json').read_text())
base = mapping['base_commit']
archived = {r['original_path']: r for r in mapping['archived_documents']}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob(path):
    size = path.stat().st_size
    digest = hashlib.sha1(b'blob ' + str(size).encode() + b'\0')
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest(), size


tree = subprocess.check_output(['git', 'ls-tree', '-r', '-z', base], cwd=ROOT)
file_count = byte_count = 0
for entry in tree.split(b'\0'):
    if not entry:
        continue
    header, filename = entry.split(b'\t', 1)
    mode, kind, expected = header.decode().split()
    name = filename.decode()
    assert kind == 'blob' and mode in ('100644', '100755'), name
    path = ROOT / (archived[name]['archive_path'] if name in archived else name)
    actual, size = blob(path)
    assert actual == expected, f'Preservation failure: {name}'
    if name in archived:
        assert sha256(path) == archived[name]['sha256'], name
    file_count += 1
    byte_count += size

navigation = ['README.md', 'REPRODUCIBILITY.md', 'docs/README.md',
              'docs/REPOSITORY_GUIDE.md', 'research/README.md', 'paper/README.md',
              'docs/archive/README.md', 'assets/learning-allocation/README.md',
              'docs/presentation/README.md']


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links += [value for key, value in attrs if key in ('src', 'href') and value]


link_count = 0
for name in navigation:
    path = ROOT / name
    text = path.read_text()
    parser = Links()
    parser.feed(text)
    links = re.findall(r'!?\[[^\]]*\]\(([^\s)]+)(?:\s+[^)]*)?\)', text) + parser.links
    for raw in links:
        url = urlsplit(raw.strip('<>'))
        if url.scheme or url.netloc:
            continue
        target = (path.parent / unquote(url.path)).resolve() if url.path else path
        assert target.exists(), f'Broken link: {name}: {raw}'
        if url.fragment and target.suffix == '.md':
            headings = re.findall(r'^#{1,6}\s+(.+)$', target.read_text(), re.M)
            slugs = {re.sub(r'[^\w\- ]', '', h.lower()).replace(' ', '-') for h in headings}
            assert url.fragment in slugs, f'Missing anchor: {name}: {raw}'
        link_count += 1

for name in ['mark.svg', 'cover.svg']:
    root = ET.parse(ROOT / 'assets/learning-allocation' / name).getroot()
    namespace = '{http://www.w3.org/2000/svg}'
    assert root.tag == namespace + 'svg'
    assert root.find(namespace + 'title') is not None
    assert root.find(namespace + 'desc') is not None
    assert root.get('viewBox')
    assert root.find('.//' + namespace + 'script') is None

# Publication navigation mirrors the already frozen conclusions; no new tests.
tests = json.loads((ROOT / 'research/adaptive_modular_gause_stage9a_resolution/analysis/statistics.json').read_text())
assert len(tests['tests']) == 16 and len(tests['guards']) == 3840
assert all(not t['success'] and t['holm_p'] < .05 for t in tests['tests'])
for test in tests['tests']:
    if not test['reference'].startswith(('F_', 'E_')):
        assert test['improving_orders'] == 0 and test['mean_pp'] > 0
    if test['reference'].startswith(('F_', 'E_')):
        assert f"{abs(test['mean_pp']):.3f}" in (ROOT / 'README.md').read_text()

result = dict(passed=True, base_commit=base, prior_files_preserved=file_count,
              prior_bytes_verified=byte_count, archived_navigation_documents=len(archived),
              current_navigation_documents=len(navigation), local_links_checked=link_count,
              valid_original_svgs=2, published_clear_conclusions_match=True,
              new_learner_runs=0, new_hypothesis_tests=0,
              note='Original paths retained; revised navigation preserved via exact archived copies. Visual review and remote publication are recorded separately.')
print(json.dumps(result, indent=2))
