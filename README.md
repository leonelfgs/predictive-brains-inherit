# Two-timescale model — *What Predictive Brains Inherit*

Code accompanying:

> **What Predictive Brains Inherit: An Evolutionary Account of Cognition**
> Leonel Gómez-Sena
> Sección Neurociencias, Facultad de Ciencias, Universidad de la República, Montevideo, Uruguay

This repository contains the complete implementation of the minimal two-timescale model described in Sections S1–S2 of the Supplementary Material. Running it reproduces every quantitative result reported in the paper, exactly.

---

## Quick start

```bash
pip install numpy matplotlib
python two_timescale_model.py --outdir results/
```

Runtime is about one minute on a laptop. No GPU, no configuration, no data files.

Outputs:

| file | contents |
| :-- | :-- |
| `proof_of_concept_priors_v3_results.json` | every reported quantity, machine-readable |
| `figureS1_encapsulation_functional_bundle.png` | Supplementary Figure S1, panels A and B |
| `figureS2_selective_cost_multiple_implementations.png` | Supplementary Figure S2, panels C and D |

---

## Expected output

The script is fully deterministic: all randomness derives from explicit seeds, there is no hidden state, and results do not depend on execution order. A correct run prints:

```
Competence criterion: MSE <= 1.266 (fitness >= -1.266).
Within-life threshold (Experiment A only): MSE <= 0.180.
A: prior distance 1.676 -> 0.720, cosine 0.964; paired advantage 3.10 steps, 95% CI (2.15, 4.12).
B: {'prior+plasticity': (-1.244, True), 'prior only': (-4.518, False),
    'plasticity only': (-1.976, False), 'neither': (-7.434, False)}
C: crossings with learning [13, 6, 5, 10, 11, 12]; without learning [None × 6].
D: {'sgd': (-1.096, 0.025), 'nlms': (-0.923, 0.021)}

Output written to: /your/path/here
  proof_of_concept_priors_v3_results.json
  figureS1_encapsulation_functional_bundle.png
  figureS2_selective_cost_multiple_implementations.png
```

These are the numbers in the manuscript, and `proof_of_concept_priors_v3_results.json` in this repository is the reference output they came from. Compare your own run against it: if the two files agree, you have reproduced the results. If they differ, something is wrong — please open an issue, and include your NumPy version.

---

## What the model does

A world with two parts, and two clocks running on it.

**The world.** A family of linear prediction tasks. A fixed vector `mu_star` is the stable structure of the family; each life draws its own task `w ~ N(mu_star, sigma_task²)`. Within a life the agent sees signals `x ~ N(0, I)` and must predict `y = w·x + noise`. So there is structure that repeats across lives, and detail that does not.

**The slow clock.** An evolutionary loop, selecting on a genome of `d + 1 = 9` parameters: an initial vector `m` and a learning rate. It can only ever discover what is stable, because that is all it sees repeated.

**The fast clock.** Within a life, `theta` starts at the inherited `m` and is updated online from prediction error. It handles whatever the slow clock could not have known.

The question the model puts is whether the slow clock's product becomes the fast clock's starting point — whether a prior is, as the paper argues, an encapsulated competence inherited from a slower process — and whether that inheritance lowers the number of selective evaluations the slow clock must pay.

### The four experiments

| | question | figure |
| :-- | :-- | :-- |
| **A** | Does the inherited prior come to encode the stable structure, and does starting from it accelerate within-life learning? | S1A |
| **B** | Are prior and plasticity complementary, or does either suffice alone? | S1B |
| **C** | Does adding a fast adaptive loop reduce the slow loop's selective budget? | S2C |
| **D** | Can structurally different update rules satisfy the same functional demand? | S2D |

---

## Two distinct thresholds

The study uses two thresholds for two different purposes. They are not interchangeable.

**Competence criterion** — used in Experiments B, C and D. Fixed *before* the runs as removal of 70% of task-specific variance:

```
MSE ≤ sigma_noise² + (1 − rho)·d·sigma_task²,  rho = 0.70
    = 0.09 + 0.30 × 8 × 0.49
    = 1.266            equivalently, fitness ≥ −1.266
```

It is independent of any observed trajectory, which is what makes the comparisons in C and D meaningful.

**Within-life threshold** — used only in Experiment A:

```
MSE ≤ 2 · sigma_noise² = 0.18
```

Twice the irreducible observation noise. It marks the point at which a *single learning trajectory* has essentially converged on its task, and is what "time to the within-life criterion" refers to in the text.

---

## Parameters

Table S1 of the Supplementary Material, plus the protocol parameters that table does not list.

| parameter | value | role |
| :-- | :-: | :-- |
| `d` | 8 | dimensionality of signals, tasks and inherited prior |
| `sigma_task` | 0.7 | lifetime-specific variation around `mu_star` |
| `obs_noise` | 0.3 | irreducible within-life observation noise |
| `lifetime` | 40 | observations available for within-life learning |
| `tasks_per_life` | 2 | independent task realisations per fitness evaluation |
| `pop` | 30 | genomes evaluated per generation |
| `generations` | 50 | selective budget per replicate |
| `elite_frac` | 0.30 | fraction retained before mutation |
| `mut_sigma` | 0.15 | Gaussian mutation scale |
| `validation_lives` | 8 | fixed independent validation set per generation |
| `explained_task_variance` | 0.70 | ρ in the competence criterion |
| `selection_batches` | 2 | task draws shared by the population each generation |
| `lr_grid` | 8 values, 0.0025–0.4 | grid for per-condition learning-rate tuning |
| replicates (Exp. C) | 6 | paired evolutionary runs, with and without plasticity |
| runs per rule (Exp. D) | 4 | independent runs for SGD and for normalized LMS |
| tuning lives | 40 | learning-rate tuning, seeds disjoint from evaluation |
| evaluation lives | 300 (A), 500 (B) | lives used for the reported statistics |
| bootstrap resamples | 4000 | percentile bootstrap, seed 123 |

---

## Design decisions worth knowing

Three choices are deliberate and affect how the numbers should be read.

**Paired comparisons.** Every life is driven by a generator seeded from an explicit `task_seed`. Two conditions given the same `task_seed` therefore see *exactly* the same tasks, signals and observation noise. The only difference between arms is the one under test, so the comparisons are genuinely paired rather than confounded by task draw.

**Per-condition learning rates.** The learning rate coevolves with the prior. Comparing an evolved prior against a zero initialisation using the *same* rate would hand the control an illegitimate handicap. Each condition is therefore tuned separately by grid search, on seeds disjoint from those used for evaluation.

**Champion selection.** `evolve()` returns the genome with the highest *validation* fitness across all generations, not the final generation's champion. The validation set never drives evolutionary selection — truncation uses the per-generation task batch — but it does determine which genome is reported. This is a mild optimistic bias, applied identically to every condition, so it cannot manufacture a difference between arms.

One further note: the standard deviations reported in Experiment D are population standard deviations (`np.std` with default `ddof=0`). With n = 4 runs the sample standard deviations would be larger by a factor of √(4/3).

---

## Files

```
two_timescale_model.py                       complete implementation, single file
README.md                                    this file
LICENSE                                      MIT
proof_of_concept_priors_v3_results.json      reference output — compare your run against this
```

The only dependencies are NumPy and Matplotlib.

---

## Reproducibility and provenance

The numerical core of `two_timescale_model.py` is unchanged from the version used to generate the published results. The only modifications are input/output conveniences that cannot affect any reported quantity: the output directory became a command-line argument instead of a hard-coded path, the four figure panels are written as the two composite figures the manuscript references, and documentation was added.

---

## Citing

Please cite the paper. If you use the code specifically, cite the archived release DOI as well.

```bibtex
@software{gomezsena_two_timescale,
  author  = {G{\'o}mez-Sena, Leonel},
  title   = {Two-timescale model for {\emph{What Predictive Brains Inherit}}},
  year    = {2026},
  version = {v3},
  doi     = {10.5281/zenodo.22018805},
  url     = {https://doi.org/10.5281/zenodo.22018805}
}
```

---

## License

MIT. See `LICENSE`.
