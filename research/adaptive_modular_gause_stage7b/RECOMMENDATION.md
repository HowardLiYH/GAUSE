# Stage 7B design recommendation

**Recommend reviewing one conventional learned top-2 routing experiment, then stop at the current approval boundary.** The saved-state diagnosis finds meaningful conditional-mean route complementarity. That supports asking whether a simple causal gate can learn useful decisions; it does not predict that it will.

The proposed G has four width-7 experts and a 52-parameter linear router, 444 trainable parameters in total. It is compared with identical-expert-width EMA H, original C and all five other Stage 7A references. The full design is 384 fresh trajectories under SGD/A-GEM, conditional on complete verification and a measured CPU gate. [Protocol](PROTOCOL.md), [methodological assessment](DESIGN_REVIEW.md), [resources](RESOURCES.md).

The current evidence also argues against treating routing as a universal retention repair. Perfect fixed-path retrieval would remove only 7 of C/F A-GEM's 20 failed served guards. Learned routing might exploit different per-input functions, but its linear partition and joint learning can fail, and gate drift introduces another forgetting mechanism. Expert-only protection is insufficient; even complete first-order A-GEM protection cannot guarantee stable discrete routes.

Preserve C as the leading experimental modular candidate, not a validated superior algorithm. Its 3.49% A-GEM prediction improvement, failed joint criterion, favorable A1 and worse early A0 retention all remain. Preserve D's useful multi-capability shared contributions, unfavorable C comparison, route-count/topology confound and retrieval/resource limitations. No shared-expert sweep follows this proposal.

This is ready for **protocol review**, not for claims of publication-ready algorithm superiority, established novelty or general continual-learning validation. If the eventual single experiment is approved, complete it once and then reassess the architecture and independent validation. If it is not approved, the preserved diagnosis/protocol remain a reproducible design record. No new training is authorized by this recommendation or its publication.
