# Stage 5C final recommendation

**Retain balanced matching as the working reference. Keep nonempty matching as a promising experimental comparator. Conclude Stage 5C.**

The evidence supports a qualified positive result. In the versioned calibration benchmark, allowing unequal but nonempty ownership improved causal prediction by 14.63% with SGD and 19.49% with A-GEM, with gains in all twelve environments and multiplicity-adjusted support. The allocator spent about 98% of post-prefix rounds grouping the A/B/C parents together and D separately. Equal task counts were a meaningful restriction in this context.

That policy still failed the agreed retention requirements in ten SGD and eight A-GEM environments. Its principal failure was A1 before recurrence, including population-best loss. A1 first acquisition was better on average, followed by greater forgetting before its return. This is stronger evidence of a retention problem than of a serving-only mistake. The mean final loss would have concealed the intermediate failure. A0 remained separately retained and checked throughout.

Unrestricted matching also improved calibration prediction, so concentration is not universally bad. But it allocated all four parents to expert 0 about a quarter of the time, reduced expert 1's actual training, and incurred more retention failures. The original balanced benchmark showed no reliable practical prediction improvement from either relaxation. None of the twelve primary contrasts passed the complete joint gate. A failed superiority test is not an equivalence finding.

## Next priority, if separately authorized

**Review selective knowledge protection before implementing fixed-capacity compositional experts.** This is a research-priority judgment, not another experimental result or authorization to develop a new mechanism.

The positive allocation effect creates a useful question: can the population keep the benefit of shared learning while retaining an acquired version such as A1? A future protection design should distinguish shared capability components from changes specific to a version; specify which old capabilities and parameter changes it protects; account for evidence uncertainty, interference and the fixed replay/compute budget; and preserve both A0 and A1 endpoints. The present aggregate A-GEM projection does not guarantee each individual capability's finite-step retention. The current study does not isolate whether sampling, conflicting protected gradients, representation interference or another factor caused its failure.

Fixed-capacity compositional architecture remains a meaningful alternative. Whole-expert ownership of a parent cannot explicitly represent the shared and version-specific components of A0/A1/B/C/D. But this study does not show that a new architecture is necessary or measure how many parameters each component needs. A compositional proposal would require its own falsifiable contract and resource-matched comparison, rather than being introduced together with a protection change.

Capacity-aware allocation is also not established. A credible capacity measure would need available and protected parameter directions, shared representations, expected learning demand, workload frequency, interference and future tasks. These can be uncertain and nonadditive. Neither counting owned tasks nor counting past updates provides that measure.

## Stopping point and publication scope

The deliverable is a reproducible synthetic mechanism study: a fixed architectural assumption was tested, a context-dependent prediction benefit was found, and a concrete retention limitation remained. Flexible matching is not claimed as novel. These results do not establish a validated superior algorithm, broad real-world generalization, world-model/control relevance or GAUSE v5 readiness.

No new M2/M4 sweep, soft balancing, protection implementation, transfer, migration, expansion, compositional architecture or control experiment is started. The original GAUSE closure and earlier stage decisions remain intact. The complete evidence, including positive and negative findings, is preserved in the [report](REPORT.md).

This recommendation was written by the implementing agent following separate design and result checks; it is not an independent external review or replication.
