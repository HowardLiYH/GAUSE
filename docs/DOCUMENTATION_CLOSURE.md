# GAUSE documentation closure record

Date: 30 November 2026. The experimental investigation is closed. This update reconciles public-facing documentation with the completed [research reassessment](../research/final_reassessment/REPORT.md); it does not conduct further research or change an algorithm.

## Public claims updated

The root README now leads with the concluded research status, qualifies reward-independent allocation, useful emergent specialization, SI, total-capacity retention and competitive-exclusion claims, and summarizes both favorable and unfavorable findings. It states that quality gating and the tested interference-aware rules did not establish reliable overall advantage over ordinary matching in the controlled neural studies.

The research index covers all completed stages and explicitly closes the incomplete M1–M6 program. The reproduction, experiment and data guides separate historical real-data materials, illustrative/synthetic pipelines and later controlled regression studies. The pitch and submission guide now give the current publication assessment. Other historical notes and the interactive explainer have prominent status notices. Paper/result directory notices mark the unchanged manuscripts, PDFs and original outputs as historical.

This is not a new version announcement, validated superior algorithm, novelty certification or publication submission. No further mechanism experiment, algorithm development, research direction or GAUSE v5 is initiated.

## Provenance and preservation

The baseline is commit **`4f1874ab562d8682071f47677a983c168a2057f2`**, the completed experimental investigation. It contains 4,567 tracked files.

All **22 revised documents** have byte-identical pre-closure copies in the [versioned archive](archive/README.md). The [closure manifest](closure_manifest.json) records their original Git blobs and SHA-256 hashes, archive paths, revised hashes and new documentation hashes. The other **4,545 previously tracked files** remain byte-identical. That includes all previous algorithm/source implementations, datasets, experiment outputs, source/config locks, protocols, statistical/verification records, manuscript sources, PDFs and figures. The interactive explainer's script and style blocks are unchanged; only its title and explanatory HTML were updated.

Previous research delivery manifests and verification programs remain unchanged. Some bind old public documentation as part of a complete snapshot; current README edits therefore require running those checks at their pinned pre-closure commit. The [current reproduction guide](../REPRODUCIBILITY.md) explains this explicitly. No historical hash was refreshed to disguise an edit.

## Verification scope

Closure verification checks:

- Every baseline file against Git, using exact original archive copies for the 22 deliberately revised documents and requiring byte identity everywhere else.
- Revised/new documentation against the closure manifest and the absence of changes to algorithm or experiment files.
- Current Markdown links and anchors, and all newly added historical-notice links. Archived text and retained historical bodies may contain old relative links; the archive index supplies original-version permalinks that retain their original context.
- The final README's numeric statements against already saved comparison tables and decisions, without recomputing a scientific experiment or selecting new results.
- The interactive page's visible closure text and unchanged script/style blocks, without executing its automatically running demonstration.

No experimental test suite, learning trajectory, sample generator, plot regeneration, dataset download or dependency installation was run during documentation closure. The reported 171 passing tests belong to the completed research checkpoint. This task's checks concern documentation and artifact preservation.

## Read-only preservation check

From the current repository root with Python 3 and a full Git history, the following reads files and hashes only. It performs no model training, statistics recomputation or sampling. The manifest cannot hash itself; Git records its version.

```sh
python3 - <<'PY'
from pathlib import Path
import hashlib, json, subprocess
root = Path.cwd()
manifest = json.loads((root / 'docs/closure_manifest.json').read_text())
changed = manifest['modified_documents']
sha = lambda data: hashlib.sha256(data).hexdigest()
count = 0
for entry in subprocess.check_output(
    ['git', 'ls-tree', '-rz', manifest['baseline_commit']]
).split(b'\0'):
    if not entry:
        continue
    header, raw_path = entry.split(b'\t', 1)
    _, kind, oid = header.split()
    assert kind == b'blob'
    path = raw_path.decode()
    current = (root / path).read_bytes()
    original = current
    if path in changed:
        record = changed[path]
        original = (root / record['archive_path']).read_bytes()
        assert sha(original) == record['before_sha256'], path
        assert sha(current) == record['after_sha256'], path
        assert oid.decode() == record['before_git_blob'], path
    blob = b'blob ' + str(len(original)).encode() + b'\0' + original
    assert hashlib.sha1(blob).hexdigest() == oid.decode(), path
    count += 1
for path, digest in manifest['added_documents'].items():
    assert sha((root / path).read_bytes()) == digest, path
assert count == manifest['baseline_file_count']
assert count - len(changed) == manifest['unchanged_previous_file_count']
print(f'Verified {count} baseline files: {len(changed)} archived document revisions; '
      f'{count - len(changed)} unchanged files. No experiments run.')
PY
```

For full scientific delivery verification, use the two read-only verifier commands in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) within the pinned research checkout. Historical runner commands remain available for independent reproduction, but their existence is not authorization to extend this closed investigation.
