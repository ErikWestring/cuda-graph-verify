# How to judge a full run

A full run (the p=113 modular-addition task, tens of thousands of steps) is judged by a person looking at its curves. No threshold, test or verdict decides it. Training is chaotic, so two trainers that are both correct still end on different numbers (ADR-0021). What you look at is whether the run goes through the same *story*.

## What to look at

Per-step metrics of each run: train loss, test loss, train accuracy, test accuracy, the pre-clip gradient norm and the total parameter norm. One panel per metric, all trainers on the same axes.

- **Step axis.** Log scale for the whole run: memorising takes a small fraction of the steps and would be squashed on a linear axis. Add a linear-axis zoom around the grokking onset to see the steepness of the rise.
- **Loss axis.** Log scale. Train loss falls by orders of magnitude; on a linear axis everything after memorising looks flat.
- **Accuracy axis.** Linear, 0 to 1. Mark chance (1/p) with a line.
- **Seeds.** With a handful of seeds, draw every seed as a thin line (or the reference as a min-to-max band with its median) rather than a mean with an error bar; a mean hides a seed that never grokked. One colour per trainer.
- **No smoothing.** Training is full-batch, so the curves carry no minibatch noise; a wiggle is real. If you smooth, smooth every trainer the same way and look at the raw curve too.
- **Same everything else.** Trainers compared on one figure must share the config, the train/test split and the seed list. Only the trainer may differ; the split fraction and weight decay move the grokking step on their own (Power et al.).

## The story of a healthy run

Nanda et al. split grokking into three phases (memorisation, circuit formation, cleanup); a fourth stage below is the steady state after. Accuracy alone shows only the first and the last; the parameter norm and the test loss show more.

1. **Memorisation.** Train loss falls fast and train accuracy reaches about 1. Test accuracy stays near chance and test loss stays high, often rising. The model stores the training pairs.
2. **Circuit formation (the plateau).** Train accuracy is at 1; test accuracy is flat near chance. This is *not* idle: the generalising (Fourier) circuit forms inside the network while the memorised solution still dominates the output. Nanda et al. see it only through hidden progress measures (restricted and excluded loss); none of the six curves above shows it directly (the logged weight entropies, described below, only hint at it), so a flat test curve does not mean nothing happens. What you can see: the parameter norm declines steadily under weight decay, and test loss may start to edge down before test accuracy moves.
3. **Cleanup (grokking).** Weight decay removes the memorising components. Test loss drops sharply and test accuracy rises from chance to about 1 in a window short against the plateau. Train loss often falls further at the same time, and the parameter norm drops fastest here. The visible jump comes *after* the circuit has formed; it is when the memorisation is cleaned away.
4. **After.** Both accuracies sit at about 1, losses keep falling slowly or settle, the parameter norm levels off. No collapse back to chance.

Why the norm matters: Omnigrok (Liu et al.) shows that generalising solutions sit at a smaller weight norm than memorising ones, and that weight decay pulling the norm down is what drives grokking in this setup. A trainer whose parameter norm does not fall, or falls on a clearly different path, is applying weight decay or the update differently, even if its accuracy curves look fine so far.

The gradient norm has no fixed textbook shape. Adam runs can show loss and gradient-norm spikes around transitions. Judge it against the reference trainer's seeds: a spike that every reference seed also has is part of the story; one only in the trainer is a finding.

## Getting the per-step curves

`cgeval certify` writes verdicts, not the per-step curves. To plot them, run a
trainer with a `MemorySink` and read `MetricName` columns from the windows (`values[seed, row,
MetricName.X]`, one row per logged step in `steps`). A window holds only some of the seeds
(`window.seeds`), so group by that before joining rows. This plots the six metrics above:

```python
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from cgeval.app.api import NANDA_SPEC
from cgeval.app.registry import build_backend
from cgeval.core.metrics import MetricName
from cgeval.core.ports import BackendName, MemorySink
from cgeval.core.spec import SeedPlan

TRAINERS = ("cpu",)  # add "eager_gpu", "cudagraph", ... on a GPU machine
METRICS = ("TRAIN_LOSS", "TEST_LOSS", "TRAIN_ACC", "TEST_ACC", "GRAD_NORM", "TOTAL_PARAM_NORM")
SEEDS = (1000, 1001)
spec = replace(NANDA_SPEC, n_steps=2000)

fig, axes = plt.subplots(3, 2, sharex=True, figsize=(10, 10))
saved = {}
for colour, trainer in enumerate(TRAINERS):
    sink = MemorySink()
    build_backend(BackendName(trainer), spec, SeedPlan().split).train(SEEDS, sink)
    # A window holds some of the seeds: join each group's rows in time, then stack the groups.
    groups: dict[tuple[int, ...], list] = {}
    for window in sink.windows:
        groups.setdefault(window.seeds, []).append(window)
    steps = np.concatenate([w.steps for w in next(iter(groups.values()))])
    values = np.concatenate(  # [seed, row, metric]
        [np.concatenate([w.values for w in ws], axis=1) for ws in groups.values()], axis=0
    )
    saved[f"{trainer}_steps"], saved[f"{trainer}_values"] = steps, values
    for ax, name in zip(axes.flat, METRICS):
        lines = ax.plot(steps, values[:, :, MetricName[name]].T, color=f"C{colour}", lw=0.8)
        lines[0].set_label(trainer)

for ax, name in zip(axes.flat, METRICS):
    ax.set(title=name, xscale="log", yscale="log" if name.endswith("LOSS") else "linear")
    if name.endswith("ACC"):
        ax.axhline(1 / spec.model.p, color="grey", ls=":")  # chance
axes[0, 0].legend()
np.savez("curves.npz", **saved)
fig.savefig("curves.png")
```

One row is logged every 100 steps, so keep `n_steps` at 100 or more.

Three logged columns give a fixed onset reading that needs no judgment about a curve: `PHASE_CODE`
(the in-graph phase machine; the first step at which it reaches 4 is the grokked onset),
`ENTROPY_W_E`, `ENTROPY_W_IN`, `ENTROPY_W_OUT` and `ENTROPY_W_U` (weight entropies, which fall as
the Fourier circuit takes over) and `WD_MULT` (the weight-decay multiplier the run applied). Use
`PHASE_CODE` for the onset step per seed and the entropies as the check that the same circuit
formed in every trainer.

## Reading an onset step

Fix one reading before you look at any trainer, and use it for every seed and trainer: for example, the first step at which test accuracy crosses halfway between chance and 1, or the step of the steepest test-loss drop. Read the same marker on the parameter norm (start of its fastest decline). The marker is a way to read the curve the same way every time, not a pass mark. Record onset step per seed, not only a median.

## Judge, in this order

1. **Did every trainer tell the story at all?** A trainer that never memorises, never groks while the reference does, or groks then collapses is wrong. Stop here.
2. **Do the phases come in the same order?** Memorisation, plateau with a falling parameter norm, cleanup, in every trainer and every seed.
3. **Is the onset of grokking in the same region?** Trainers differ by seed and by rounding, so the exact step differs. Look at whether the trainer's onsets sit among the reference trainer's own seed-to-seed spread. A trainer whose onsets all sit on one side of, or outside, every reference seed is suspect.
4. **Does the plateau match?** A matching memorisation step says nothing about what comes after. For each seed, read test loss and the parameter norm at about 2x and 3x that seed's memorisation step, and place the trainer's values among the reference trainer's seeds. A trainer that applies weight decay or the update wrongly shows it here first. This is a place to look, not a limit.
5. **Is the shape the same?** The steepness of the test-accuracy rise, the length of the plateau, the path of the parameter norm, the test-loss rise and fall, any bumps in the gradient norm. A trainer with a new spike, a sawtooth or a drifting plateau is suspect.
6. **Do the ends agree?** Final test accuracy near 1, final losses small and the final parameter norm in the reference's range in all trainers. Do not compare final values to more digits than the seed spread allows.

## The learning-rate look: a sanity check

You take this look by hand. No stage runs it (the short-run stage S5 was retired). It never blocks anything. The hard gates are S0 to S4 (bit-exact parity and error margins on single operations and steps). S6, the full run, is a soft check.

**What it does.** Train a trainer and the reference on the same seeds with the snippet above and read when each memorises and groks. With a second run at a changed learning rate, it shows whether those steps move.

**What it helps with.** Catching a trainer with something badly implemented that only shows over many steps, which a one-step check cannot see: a trainer that never memorises, one that groks far outside the reference trainer's seed spread, or one whose phases do not move when the learning rate changes (the setting may never reach the optimizer).

**What it cannot measure.**
- Small errors. The number of seeds needed to see a shift grows with one over the square of its size: a shift half as large needs four times the seeds. A 1% optimizer error is out of reach.
- A fault that keeps the learning-rate response. A wrong weight decay still trains faster at a higher rate.
- Equality. Two correct trainers end on different numbers; only the hard gates speak to equality.
- Grokking, in a run too short to reach it.
- Shifts smaller than the logging interval.
- Seeds that never reach a phase are not missing data: count them as not reached by the last step, or the fast seeds bias the picture.

The question is whether the result seems reasonable to someone who knows the task, and the answer comes from looking, not from a number.

- **Does it memorise when you expect it to?** Train loss should fall and train accuracy climb to about 1, at about the step the reference trainer does it.
- **Does it grok when you expect it to?** Only a long enough run can answer. A short run that stops on the plateau says nothing about grokking, either way.
- **Does it react to a change the way it should?** Run the same seeds at 1x and 2x the learning rate (`replace(spec.optim, lr=2 * spec.optim.lr)`). The working expectation is that the 2x run gets through its phases sooner. If nothing moves, something may be wrong: the setting may never reach the optimizer. This is an expectation, not a law: too high a rate can make training unstable (Thilak et al.) and delay or lose grokking.

Log often enough to see the move. A phase step is only known to the nearest logged step: with metrics every 100 steps, a learning rate 50% too high moved none of the compared phase steps in a 2000-step run. No expected step numbers are given here: take the reference trainer's seeds as the expectation.

### How many seeds

Pair the seeds: run both trainers on the same seeds and compare each seed with itself. For a paired test at the 5% level (two-sided) with 80% power, the seeds needed are

n = ((z₀.₉₇₅ + z₀.₈) · sd / shift)², with z₀.₉₇₅ + z₀.₈ ≈ 2.8,

where shift is the move to detect and sd the spread of the per-seed differences, both on the log of the grokked step. A 50-seed run of the vectorized trainer at 1x, 2x and 3x the learning rate (`scripts/measure_lr_response.py`, results in `results/lr_response/cgvec_p113.json`) gives both:

- **Shift.** The log grokked step falls about 1.1 times the log of the learning-rate factor, so a learning rate off by a fraction e moves it by about 1.1 · log(1 + e).
- **Spread.** Between 0.16 and 0.41. 0.16 is the spread of a seed's differences across learning rates in the same trainer, where the seed keeps its identity. 0.41 (0.29 · √2) is the case where rounding chaos decorrelates the two trainers' runs of a seed, so each side brings the full between-seed spread of 0.29.

That puts a 10% learning-rate error at about 18 to 120 seeds, a 50% error at about 2 to 7 (the formula gives fewer, but a paired test needs a few seeds to estimate its spread), and a 2x error within reach of any run. Which end applies is set by a run of the vectorized and the eager trainer at 1x on the same seeds; this repo does not include one.

- Seeds that never grok within the run (5 of 50 at 1x in 20000 steps) are censored, not missing. Never drop them: use a sign test on the pairs, or compare Kaplan-Meier curves of the grokked step.
- The memorisation step is no learning-rate sensor: its median moved only from 680 to 620 to 600 steps across 1x, 2x and 3x.
- Report how many seeds a claim rests on, and the spread, next to the claim (Colas et al.; Agarwal et al.; Bouthillier et al.).

## Rules of the eye

- Compare a trainer against the reference trainer's seed spread, never against one reference seed.
- Use all the seeds the run has; one seed shows nothing about spread.
- Same seed in two trainers is not the same curve: rounding differences grow with the step count, so per-seed curves drift apart and the onsets of one seed can differ. Compare spreads, not seed pairs.
- A trainer that looks different is not proven wrong by the curve. Bitwise parity (ADR-0015) and the error margins on single operations and steps decide correctness; the curves are the picture of the whole run and the place to see what those tests cannot.
- Look before you read summary numbers, so the numbers do not set what you see.

## The note

The note is the result. Write it next to the run:

- what was run: trainers, seeds, config and commit, and which trainer is the reference;
- the figures you looked at;
- per seed and trainer: memorisation end, grokking onset (with the reading you used), whether the parameter norm declined, final test accuracy;
- anything odd, with the step and seed where you saw it, and whether the reference shows it too;
- your reading in plain words: same story or not, and what differs. No pass or fail.

## References

- Power, Burda, Edwards, Babuschkin, Misra (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.*
- Nanda, Chan, Lieberum, Smith, Steinhardt (2023). *Progress measures for grokking via mechanistic interpretability.* ICLR 2023.
- Liu, Michaud, Tegmark (2023). *Omnigrok: Grokking Beyond Algorithmic Data.* ICLR 2023.
- Thilak, Littwin, Zhai, Saremi, Paiss, Susskind (2022). *The Slingshot Mechanism: An Empirical Study of Adaptive Optimizers and the Grokking Phenomenon.*
- Colas, Sigaud, Oudeyer (2018). *How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments.* arXiv:1806.08295.
- Agarwal, Schwarzer, Castro, Courville, Bellemare (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021, arXiv:2108.13264.
- Bouthillier et al. (2021). *Accounting for Variance in Machine Learning Benchmarks.* MLSys 2021, arXiv:2103.03098.
