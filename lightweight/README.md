# Learning Allocation: lightweight inspection package

**Yuhao Li · Technical report · Editorial revision 2 · 1 December 2026**

This small package contains the paper, one-page brief, complete CLEAR summary tables, saved allocation diagnostics, figures and minimal analysis code. It requires no dataset, encoder, GPU or model fitting. The full evidence remains in the [repository](https://github.com/HowardLiYH/learning-allocation).

## Verify and inspect

Unzip the download, open a terminal in its directory, then run:

```sh
python3 verify.py
```

Requires Python 3.11 or later; the verifier uses only the standard library. It checks SHA-256 hashes, all 17 CLEAR configurations, all 16 reported contrast arithmetic identities, frozen decisions and the two allocation headlines. It does **not** rerun learners, reconstruct statistics from raw trajectories or independently replicate the experiments. Those tasks use the pinned full archive.

Optional figure rebuild:

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-figures.txt
python3 plot.py
```

`plot.py` draws six selected descriptive error levels and all sixteen existing ordinary confidence intervals. It does not invent pairwise tests among external baselines. The paper reports all seventeen configurations and all prospective tests.

## Source and scope

Experimental evidence is frozen at [`c030fd1`](https://github.com/HowardLiYH/learning-allocation/tree/c030fd1febe69e87e31d3a85cf92a84981189884). `PROVENANCE.json` maps every copied summary to its path, immutable URL and SHA-256. `MANIFEST.json` covers package contents; a separately published SHA-256 covers the ZIP. Hashes detect accidental differences, not independent scientific validity.

- **96.1%**: synthetic G + A-GEM mean expert eligibility per minibatch, despite two active experts per input. Eligibility is not damage.
- **48/48**: CLEAR C trajectories train only modules 0/1. Twelve orders, two initializations and two update rules; not 48 independent datasets.
- The two findings come from different architectures and settings, not a matched causal comparison.
- Small CLEAR gains over internal controls failed practical and retention requirements. No validated superior algorithm or new theorem is claimed.

[Complete reproduction guide](https://github.com/HowardLiYH/learning-allocation/blob/main/REPRODUCIBILITY.md) · [Claim audit](https://github.com/HowardLiYH/learning-allocation/blob/c0b89ad685f168218290ad292a7917e042325b90/research/adaptive_modular_gause_stage9b/CLAIM_EVIDENCE.md) · [Project page](https://HowardLiYH.github.io/learning-allocation/)

The package is an editorial inspection release, not a new algorithm version. Code and research materials retain the repository's MIT license; the separately hosted website template has its own attribution and license. Video narration is synthetic and is not Yuhao Li's voice.
