# Presenting Learning Allocation

Use this as preparation, not as a script claiming knowledge you have not yet verified personally.

## A short description

“Learning Allocation is an empirical study of modular continual learning. I investigated when sparse computation translates into useful learning and retained capabilities, using controlled synthetic studies and independent CLEAR validation. The completed evidence did not validate a superior new algorithm. Its clearest observations concern broad minibatch learning eligibility despite sparse predictions, and unused training paths in the real-image experiment.”

## Questions to be ready to explain

1. **What is the contribution?** A bounded, reproducible empirical reassessment, including negative results and a precise measurement framework. Neither a new theorem nor a validated superior method.
2. **Why can two active experts expose almost all four experts to learning?** Different examples choose different pairs. A batch update can involve their union. Derive `1 - (1-p)^n` only under conditional independence; do not fit the measured 96.1% using the idealized example.
3. **Why distinguish eligibility from actual change and harm?** Permission to update does not guarantee a nonzero gradient, and a nonzero change may help, hurt or leave an old capability unchanged.
4. **What did CLEAR establish?** All 48 C trajectories trained only one pair. Small C/F gains failed the prospective practical and retention requirements. C lost prediction to the monolith and five external baselines in every order under both rules.
5. **What caused single-path training?** The experiment did not isolate a cause. Cold start, selection, switching costs, tie handling and the representation are hypotheses.
6. **How was uncertainty handled?** Average two initializations within each of twelve orders before paired inference. Preserve sixteen Holm tests and all 3,840 retention guards. Orders are not independent datasets.
7. **What are the strongest limitations?** One synthetic family and one frozen-feature real-image benchmark; adaptive progression across stages; no reproduced SEED/LMC/modern CL-MoE baseline; architecture-package confounds.
8. **How does this connect to a PhD in world models and control?** It motivates questions about what learned systems must retain during adaptation. It is not itself a control or dynamics result.

## Conservative CV wording

**Learning Allocation — empirical research project (Yuhao Li).** Investigated resource-constrained modular continual learning through controlled synthetic studies and independent CLEAR validation; documented sparse-activation/learning-allocation distinctions, negative results, reproducible analyses and resource accounting.

Do not describe the technical report as accepted, peer-reviewed, state of the art or a new validated algorithm. There is no asserted venue, DOI or admission outcome.
