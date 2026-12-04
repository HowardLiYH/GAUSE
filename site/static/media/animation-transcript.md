# Learning Allocation — animated overview

**Yuhao Li · 58 seconds · 4 December 2026**

Synthetic narration (Kokoro Michael), not a recording of the author’s voice.

The batch animation is illustrative. Synthetic G + A-GEM and CLEAR C are different architectures and settings, not a matched causal comparison.

## 00:00:00 — When do experts actually learn?

Learning Allocation asks: when do experts actually learn?

## 00:00:05 — Predict first. Then learn.

A router selects two of four experts and combines their predictions. Feedback arrives before the learning update.

## 00:00:14 — A batch can reach every expert.

Across a batch, different examples can select different pairs, making all four experts eligible.

## 00:00:22 — Sparse inputs. Broad eligibility.

In our synthetic learned-router study, average batch eligibility reached ninety-six point one percent with A-GEM. Eligibility does not prove forgetting.

## 00:00:34 — Only one pair changed.

In a separate CLEAR image study, all forty-eight fine-grained runs changed only the same two modules. These settings are not a matched causal comparison.

## 00:00:45 — Measure what actually learns.

Some contributions were useful, but our overall benefit criteria were not met. Measure what predicts, what changes, and what survives when old tasks return.

## Evidence and interpretation

- **Synthetic G + A-GEM:** 96.1% is mean expert eligibility per minibatch, not actual damage or forgetting.
- **CLEAR C:** all 48 trajectories changed modules 0/1 only; 12 orders × 2 initializations × 2 update rules on one fixed dataset. The cause is unresolved.
- **Overall benefit:** none of the prospectively specified complete criteria passed in the completed architecture, learned-routing and CLEAR studies. Conditional useful contributions remain documented.

[Paper and complete findings](https://howardliyh.github.io/learning-allocation/) · [Animation sources and claim traceability](https://github.com/HowardLiYH/learning-allocation/tree/main/docs/animated-overview)
