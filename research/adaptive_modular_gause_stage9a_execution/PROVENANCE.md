# Feature remedy provenance and redistribution

## Pinned sources and verified artifact identity

- [CLEAR author site](https://clear-benchmark.github.io/) links the July 2022 release and its author documentation.
- [Release documentation](https://linzhiqiu.gitbook.io/the-clear-benchmark/documentation/download-clear-10-clear-100) describes loading the bucket-0 MoCo checkpoint as ResNet-50 with an identity final layer, strict loading, frozen parameters and evaluation mode.
- [Publisher revision](https://huggingface.co/datasets/elvishelvis6/CLEAR-Continual_Learning_Benchmark/tree/b518a845a98f1c913497ab98a19727cb65b74e65) fixes the archives. The earlier [publisher inventory](../adaptive_modular_gause_stage9a/intake/huggingface_inventory.json) records expected LFS hashes; the [independent verifier](verification/independent_stop_checks.json) confirms both full local hashes.
- [Author extraction source](https://github.com/linzhiqiu/continual-learning/blob/620cab4a7d99921fde73b67b53879470533cb39a/prepare_features.py), Git blob `454e907b1769ba6ed56e3fd8d884d6711fb83875`, specifies Resize(224), CenterCrop(224), tensor conversion and fixed ImageNet normalization. Its unconditional CUDA input call requires the approved CPU adaptation.
- [Author README](https://github.com/linzhiqiu/continual-learning/blob/620cab4a7d99921fde73b67b53879470533cb39a/README.md), blob `f795c07160603b47ebe7dbb9b1edc37d344864d1`, describes self-supervised MoCo V2 bucket pretraining and feature preparation. This is documented historical provenance, not an independently reproduced pretraining run.

The exact encoder hash and size are in [encoder.json](intake/encoder.json). The 110 feature-file hashes and verified tensor counts are in [released_feature_manifest.json](intake/released_feature_manifest.json). Released feature bytes were only read and remain unchanged.

## Pinned CPU adapter and numerical environment

[frozen_encoder.py](frozen_encoder.py) uses `map_location='cpu'`, `weights_only=True`, strict state loading, `eval()` and `requires_grad_(False)`. Only loading and integrity checks ran; **no forward extraction occurred**. The adapter is not a passing parity implementation or authorization to bypass the stopped gate.

Its proposed image path is PIL byte decoding followed by RGB conversion, bilinear short-edge Resize(224) with explicit `antialias=True`, CenterCrop(224), RGB/255 float32 tensor conversion and the author's ImageNet mean/std. PIL bilinear resizing already antialiases; the explicit flag documents that behavior. No EXIF orientation correction, learned preprocessing or alternative encoder is introduced. The original author package versions were not provided; the fixed development-image parity gate is still required to establish numerical compatibility and has not run.

The installed environment checked here is Python 3.11.7, NumPy 1.26.4, PyTorch 2.12.0, torchvision 0.27.0 and Pillow 10.2.0, on arm64 macOS 15.3.1, with libjpeg 9.0 and no libjpeg-turbo. Torch uses Accelerate and one numerical/interop thread. Build settings, transform-function source hashes and exact preprocessing values are in [numerical_environment.json](intake/numerical_environment.json). `psutil` 5.9.0 supplies the process monitor. No new dependencies were installed.

## Licensing and artifact scope

Attribute the dataset to **Zhiqiu Lin, Jia Shi, Deepak Pathak and Deva Ramanan, “The CLEAR Benchmark: Continual LEArning on Real-World Imagery,” NeurIPS Datasets and Benchmarks 2021**. The [project page](https://clear-benchmark.github.io/) declares CC BY; its [pinned dataset card](https://huggingface.co/datasets/elvishelvis6/CLEAR-Continual_Learning_Benchmark/blob/b518a845a98f1c913497ab98a19727cb65b74e65/README.md) declares CC BY 4.0. Derived dataset manifests retain that attribution.

Per-image metadata records six Creative Commons 2.0 license types, including noncommercial, no-derivatives and share-alike terms; [aggregate counts](intake/data_audit.json) preserve the distinctions. The author curation README separately restricts its code to noncommercial use and retains third-party licenses. None of those materials is relicensed as GAUSE MIT code.

Only newly written checking code, derived identifiers/paths/hashes, aggregate metadata and provenance references are published. No raw image, extracted feature array, checkpoint, copied author source, or photographer's personal metadata is redistributed. The full public image manifest contains the additional 550 bucket-0 test IDs for release provenance, explicitly marked bucket 0; those images are excluded from the overlap decision and the approved evaluation set. This limited artifact plan does not assert blanket redistribution rights over the underlying photos or weights.
