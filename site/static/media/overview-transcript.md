# Learning Allocation — video transcript

Research by Yuhao Li. Synthetic narration: macOS Samantha. Not the author's voice.

## Learning Allocation

Learning Allocation asks a simple question. When does modular computation become useful learning that survives future adaptation? This research project by Yuhao Li follows that question through controlled synthetic experiments and an independent real-image study. The outcome is an empirical reassessment, not a claim of a superior new algorithm.

## An active expert is not necessarily a learning expert.

A network may contain four experts and use only two for a prediction. But prediction does not tell us which parameters are allowed to learn, which actually change, or whether the changes help an old task. The study separates seven objects: stored capacity, prediction activation, update eligibility, actual change, acquired competence, functional reuse, and retained capability.

## Sparse prediction. Broad learning exposure.

In the synthetic learned-routing experiment, each input activates two of four experts. Yet, with A-GEM, an average of ninety-six point one percent of experts become eligible for each minibatch update. Different examples can select different pairs, so their union can include most experts. This measures learning exposure. It does not prove that those updates caused interference or forgetting.

## Available capacity. Unused learning paths.

The CLEAR real-image experiment showed a different pattern. All forty-eight fine-grained C trajectories trained exclusively through modules zero and one. Modules two and three never changed. These are twelve orders, two initializations, and two update rules on one fixed dataset. This is not a matched causal comparison with the synthetic learned router, and the cause of single-path training remains unresolved.

## Small internal gains did not establish superiority.

CLEAR included seventeen configurations and four hundred and eight reporting trajectories. Fine-grained C improved over its selector-matched whole-expert control by only zero point zero four three percentage points with SGD, and zero point zero five six with A-GEM. Both fell below the prospective two-point target and failed retention guards. C predicted worse than the monolith and all five external baselines in every order under both update rules.

## Useful contributions. Bounded conclusions.

There were positive findings: modest synthetic gains, useful shared-module contributions, and input-dependent predictions that could outperform a fixed path within the same model. But none established the required overall benefit. The study covers one synthetic calibration family and one frozen-feature image benchmark. It does not establish a new theorem, a universal method ranking, or a causal explanation of allocation collapse.

## Measure what actually learns.

The central lesson is to measure what actually learns, then test what remains useful when old tasks return. The project page links the paper, a one-page brief, a small inspection package, and the complete preserved evidence. This presentation uses synthetic narration. Connections to world models and control are future motivation, not results of this study.
