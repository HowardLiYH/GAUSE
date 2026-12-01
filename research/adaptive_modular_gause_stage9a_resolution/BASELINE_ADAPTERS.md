# External baseline fidelity contract

Frozen before fitting. [Source commits and blobs](sources/baselines.json). These are bounded head-only adaptations on frozen features, not reproductions of the papers' image-network experiments. Every method receives the same public context, one incoming minibatch, 120-record reservoir and at most 16 replay-record accesses. No data augmentation, custom cosine classifier, momentum, weight decay or additional optimizer step is introduced.

## DER++

The pinned Mammoth objective gives current mean CE + .1 replay mean-squared logits + .5 replay mean CE. The MSE mean includes both records and all eleven coordinates. Two independently randomized draws contain up to eight records each; repeated records across the draws count twice. The stored logits are the full pre-update prediction. This is the prospectively approved bounded 8+8 adaptation of the source's two replay calls.

## ER-ACE

The [paper's §4.3](https://arxiv.org/html/2104.05025v3#S4.SS3) defines current classes as those present in the incoming minibatch. Therefore current CE is normalized over exactly that set, including returning classes; replay CE is unmasked over the fixed eleven-class output space as required by the Stage 9A protocol. Track the seen-class union for audit, not as an inference mask. Apply the current mask from the first minibatch and replay as soon as the buffer is nonempty, consistent with the author's forced task-free execution. Inference always uses all eleven logits.

The author and Mammoth source also unmask the numeric suffix beginning at the largest seen label. With arbitrary recurrent labels, that suffix includes a previously seen but currently absent maximum label, and can exclude unseen lower labels. It is not the paper's current-batch set. The adapter follows the paper's explicit set definition, rather than importing the suffix operation. Mammoth's optional first-task delay and cosine classifier are also omitted under the approved task-free/fixed-head contract. Fixtures must cover an all-class batch, subset-only recurrence, a singleton batch, unseen lower labels, first-episode replay and all-class inference. A singleton current batch has zero masked CE gradient; it must not be repaired with another loss.

## PVBF-D

Implement the published no-D-CWR ablation: ACE plus parameter-correlation calculation and encourage/consolidate gradient scaling. At each observed episode start retain one weight reference. At its end compute absolute displacement, divide by its global parameter mean, min-max map the resulting vector into [.5,2], and update the coordinatewise historical maximum. The first episode uses unscaled SGD; later episodes divide the gradient by that stored maximum before the common norm clipping. Returns are new public episode boundaries, as prospectively approved. Persistent reference and correlation vectors count toward the common manager allowance. No classifier-copy states or classifier resets are used.

No verified author implementation was found. The paper's normalization equations are defined only when the mean displacement and min-max span are positive. This implementation will **stop on either zero/nonfinite denominator** and preserve the failing state. It will not introduce an epsilon, replace correlations by one, skip a boundary or invent a fallback rule. Verification checks the equations against an independent scalar fixture and checks that this failure path triggers. Actual boundary denominators must be logged throughout development/preflight/reporting; an encountered degeneracy is a material gate failure, not an authorized variant. This makes the undefined case explicit without claiming an undocumented author convention.

## ER and linear ER

Use .5 current mean CE + .5 replay mean CE, or current CE alone when the reservoir is empty. Linear ER uses the separately approved 22,649-parameter affine head, the same memory/access limits and its own prescribed initialization stream. All losses normalize a short batch by its actual size.

All adaptations, source divergences and verification outcomes remain visible even if the study stops. No baseline may be dropped or replaced to pass a gate.
