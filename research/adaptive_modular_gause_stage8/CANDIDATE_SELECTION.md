# Candidate selection, frozen before independent outcomes

**Recommendation: retain C as an interpretable experimental candidate; do not designate a winning algorithm.** This is a post-calibration research decision, prospectively recorded for a different future problem. It is not an unbiased estimate of performance after searching architectures.

| Configuration | Role in independent validation | Reason and restriction |
|---|---|---|
| A, width-32 monolith | Essential reference under SGD/A-GEM; backbone for external replay baselines | Tests whether division of capacity is useful at all. All hidden units participate; more active weights do not invalidate equal stored capacity. |
| B, two width-16 balanced experts | Historical reference | Exposes effects of the hard equal-count prior. Large gains over B alone are insufficient. |
| E, two width-16 nonempty experts | Strong whole-expert comparator | Consistent calibration prediction benefits, with unresolved retention weakness. Not an established safe default. |
| F, two width-16 local EMA experts | Main routing-matched control | C/F isolates the segmentation/composition package under the same path-selection rule, while differing in route count and function class. |
| C, four width-8, top-2 additive composition | Leading modular research candidate | Modest A-GEM prediction evidence, useful cross-capability contributions, transparent dependencies; all full criteria still fail. |
| H, four width-7, same EMA composition | Capacity control | Keeps reduced capacity visible; not selected because of its Stage 7B mean. |
| D, shared plus routed modules | Preserved, excluded from proposed training matrix | Useful shared contribution and a favorable endpoint do not establish overall benefit. Sharing/path-count confound remains. No refinement sweep. |
| G, four width-7 plus linear gate | Preserved, excluded from proposed training matrix | Real dynamic routing benefit within its own function, failed cross-system criteria, greater work and nearly dense batch opportunity. No router variants. |

SGD and A-GEM remain separate contracts; do not average them or select whichever happens to look best on reporting. The independent proposal uses both and compares them with external replay methods. It adapts input/output dimensions to classification explicitly; it does not claim identical 448-parameter calibration capacity or exact baseline trajectory parity across datasets.

C does not yet deserve a new method name, GAUSE version release, superiority claim, semantic-specialization label, or deployment recommendation. Selection will not change after independent outcomes: if C fails, publish that failure and reassess the contribution without replacing it post hoc with H, D, G or another optimizer.
