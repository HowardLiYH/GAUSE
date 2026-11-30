# Exact storage and resource boundary

The learner allocates a single contiguous `uint8[14336]`. Every evidence and manager array is a non-object NumPy view of that allocation. There is no second copy in the live learner. Array descriptors, Python objects and transient working arrays are accounted separately; 14,336 bytes describes packed payload, not process resident memory.

| Byte interval (half open) | Payload | Bytes |
|---|---|---:|
| 0–3920 | 5×7 replay observations | 3,920 |
| 3920–8400 | 5×8 discovery observations | 4,480 |
| 8400–12880 | 5×8 audit observations | 4,480 |
| 12880–14160 | 5×256 capability metadata | 1,280 |
| 14160–14336 | Global manager metadata | 176 |
| Total | 115 examples and metadata | **14,336** |

Each observation is 12 little-endian float64 inputs (96 bytes), one float64 target (8) and one uint64 ID (8). `id=t*64+offset`: training offsets 0–15, scoring 16–23 (not stored), discovery 24–27, audit 28–31. Thus timestamp and channel are recoverable without hidden per-observation fields. Bucket header records parent, version, capability and schema. The input duplicates observable parent/version context and is checked against the header at insertion. Repeated observations are identified by ID, not numeric equality of inputs. Replay retains the last seven training observations, discovery the last eight discovery observations; audit freezes at eight until consumed.

`verification/layout.json` is generated from actual dtype field offsets and storage sharing. Metadata revises the Stage 4A.1 sketch **before execution**, within its unchanged allowance: unused handover fields are replaced with per-expert sample variance, assessment and EMA model revisions, audit consumption/refresh bookkeeping. Full functional entries are derived from these packed statistics, observations and current model revisions, rather than stored as Python dictionaries.

The 256-byte record contains: four 32-bit identity/schema fields; three counts and three ring positions; consumed flag; two statuses; historical protection recipient; six alignment-reserve bytes; last-observed time and evidence revision; zero-reference sum/count; two EMA means, EMA count/time and two model revisions; two assessment means and variances; assessment time, two model revisions and evidence revision; two audit means; block ID, consumed/ready timestamps, query counts and total refill-wait time. The remaining 16 bytes are reserved. The 176-byte global record contains four latest-version pointers, two model revisions, current time, four fixed settings, four reserved counters, unknown-context counter, previous capability and 56 reserved bytes. Reserved bytes cannot become an unreported sample cache.

Outside evidence allowance, model weights occupy **3,584 bytes** (448 float64 parameters). Fixed common engine payload is 4 bytes of balanced ownership, 50 bytes of last-visit recipient history and an 8-byte history count. Instrumentation counts occupy 96 bytes and cannot affect decisions. Python integer seed/rule references, object/array headers and imported runtime are separately reported via shallow size inventory and measured process RSS. Temporary forward caches, gradients, sampled replay copies and output dictionaries are transient; no persistent optimizer state is used.

Generator directions, future schedule, evaluator probes, raw result files and checkpoint snapshots belong to the external experiment harness. The learner's `step` accepts only current input/target and quality batches. It cannot access the environment or probe arrays. The harness holds at most 120 snapshots per trajectory for compressed output; none can be read by learning/observers. These experiment-artifact and evaluator allocations are included in measured process peaks, not falsely represented as part of the deployable learner budget.

`results/profile/memory_profile.json` records a 100-step traced allocation peak (which includes the external harness), process RSS and fixed-state payload. Full trajectories record process peak RSS too. These measurements distinguish actual packed bytes from total executable memory; they do not claim Python runs in 14 KB.
