# Independent settings audit and correction

The user's settings concern is correct. Stage 5A did **not** retain the effective learning rate and switching cost used by Stages 2–3.

| Setting | Stages 2–3 effective configuration | Stage 5A actual implementation |
|---|---:|---:|
| Learning rate | .1 | .03 |
| Matching switch cost | .03 | .1 |
| EMA source | Pre-update current training loss, 16 examples | Pre-update separate scoring loss, 8 examples |
| Replay per capability | 32 examples / four task labels | 7 examples / five versioned capabilities |
| Model input | Eight continuous + four task one-hots | Seven continuous + four parent one-hots + observed version scalar |
| Sequence | Historical nine visits | Separate twelve-visit calibration sequence |

The effective import chain is:

1. `research/neural_pilot/core.py::Config` defines defaults `lr=.03`, `switch_cost=.1`.
2. `research/quality_gate/core.py::CFG` explicitly replaces them with `lr=.1`, `switch_cost=.03`.
3. `research/adaptive_modular_gause/core/allocation.py` imports that **replaced CFG**, and Stage 2's engine uses it for both matching and parameter updates.
4. `research/adaptive_modular_gause_stage3/core.py` sets `CFG=s2.CFG`, preserving the Stage 2 effective values.
5. Stage 5A's locked `configs/protocol.json` states .03/.1. Its new `learner.py` directly uses `.03*update` and matching cost `.1`; these match the original dataclass defaults, **not** the effective Stage 2–3 configuration.

Stage 5A's specification said these values “remain fixed” and described numerical mechanisms as inherited without disclosing this parameter difference. That framing was inaccurate. The earlier file is preserved for provenance; this is the explicit correction. Code/configuration consistency and the source lock demonstrate what actually ran. No claim about an intentional causal rationale for the changed values is warranted by those records.

The four Stage 5A observers still share identical underlying trajectories and settings, so their within-study comparisons and failed readiness decision remain intact. However, comparisons with Stages 2–3 confound benchmark, feedback, version context, memory split, learning rate and switch penalty. A smaller learning rate and larger switching cost can affect learning, forgetting and assignment stability; the present data do not isolate either effect. No retraining, correction run or alternative hyperparameter is authorized here.

Stage 5A.1 uses exactly the saved Stage 5A states and .1 switching penalty. It preserves all earlier numerical results and interprets this as a separate exploratory setting. The machine-readable audit records source locations, hashes, parsed defaults/replacement values and actual Stage 5A constants.
