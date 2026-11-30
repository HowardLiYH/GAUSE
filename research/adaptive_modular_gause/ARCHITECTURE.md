# Adaptive Modular GAUSE architecture

## Original reference and present implementation

The historical reference couples current loss-derived quality with an exponentially reinforced task affinity. The winner receives one SGD update; a separate causal loss-EMA server predicts. Historical implementation variants were not interchangeable. This study specifically reuses the audited V4-derived neural score and the fixed configuration in `research/quality_gate/core.py`, with byte-parity tests against that implementation.

The revised architecture separates responsibilities so a change to protection can be tested without inventing another allocation score. It is currently an experimental harness with established update methods, not a claim of a novel superior algorithm.

```mermaid
flowchart TD
    X[Current input and observed task] --> S[Causal EMA prediction server]
    S --> P[Pre-update prediction]
    Y[Current target arrives] --> L[Current expert losses]
    P --> E[Score causal prediction]
    Y --> E
    L --> A[Original GAUSE / quality gate / matching / monolith]
    A --> W[Selected training recipient]
    H[Completed-visit recipient history] --> O[Historical protection map]
    O --> M[Eligible inactive-task FIFO samples]
    W --> U[SGD / replay / A-GEM]
    M --> U
    U --> C[Global clip and one committed update]
    C --> Q[Independent current quality assessment]
    Q --> G[Inherited affinity update where applicable]
    C --> F[Insert observed training examples into FIFO]
    C --> H
    D[Independent observer probes] -. read only .-> R[Capability / retention / recovery diagnostics]
    C -. state snapshot .-> R
```

The observer has no return edge into the causal algorithm. Current targets may influence training allocation after the prediction has been made; they may not select that prediction's server. Transition detection receives the observed current task, not advance schedule boundaries.

| Module | Responsibility | Current status |
|---|---|---|
| `core/allocation.py` | Original/gated score or balanced matching; inherited tie behavior | Implemented; fixed parameters |
| `core/serving.py` | Prediction using historical task-loss EMA | Implemented; inherited |
| `core/memory.py` | Training-only per-task FIFO and deterministic balanced samples | Implemented |
| `core/protection_sets.py` | Last-completed-visit dominant recipient, inactive-task filter | Implemented causal proxy |
| `core/update_rules.py` | SGD, replay mixture, A-GEM projection and clipping | Implemented established methods |
| `core/engine.py` | Ordering, state, exactly one commit, checkpoint continuation | Implemented |
| `core/diagnostics.py` | Independent capability/serving decomposition and probe losses | Implemented observer only |
| `core/resources.py` | Numeric state and learning/observer operation accounting | Implemented |
| Dynamic retention handover | Transfer verified obligations between experts | Proposed only; not authorized |
| Functional expert state / renewal / backbone sharing | New allocation, plasticity or architecture mechanisms | Proposed only; not authorized |

## M1–M6 interpretation

| Mechanism | Question in the new program | Stage 2 treatment |
|---|---|---|
| M1 method selection | Which learning method is suitable under the available feedback? | No online method selector; three update arms fixed externally |
| M2 allocation | Who should learn each observation, and when should assignments change? | Four fixed existing systems; no new allocator |
| M3 knowledge protection | How should a selected learner update without destroying needed history? | The immediate factorial experiment |
| M4 expert state/affinity | What state estimates support decisions? | Original affinity and EMA retained; diagnostics do not control learning |
| M5 adaptation | When should tasks, ownership or capacity be reassessed? | Inherited continuous allocation; no new trigger/reset |
| M6 integration | Do independently justified mechanisms interact usefully? | Narrow allocation-by-update interaction; no full M1–M6 sweep |

## Information and resource contracts

Training can see current labeled minibatches, the independent current quality batch, stored prior training examples, its own parameters and causal history. It cannot see hidden task families, future drift, independent evaluator labels, best-expert oracle decisions or future observations. Replay excludes the active task and inserts new examples after the commit.

Each system has 448 learned parameters and a maximum of 128 stored training examples. The population has two independently parameterized models; the monolith has one shared model whose parameters affect every task. Both have 900 conceptual updates. They differ in historical gradient work, widths, serving evaluations and observer cost; these are measured rather than described as compute matched.

Full scientific details and qualifications are in [PROTOCOL.md](PROTOCOL.md), [MATHEMATICS.md](MATHEMATICS.md) and [DESIGN_REVIEW.md](DESIGN_REVIEW.md). Completion evidence is tracked in [README.md](README.md).
