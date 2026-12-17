# CNT Autopilot: methodology

## Problem

For each specimen (one CVD synthesis), estimate the population distribution of carbon-nanotube **outer diameters**.
The score is the official 1-Wasserstein distance: the mean absolute difference over 1000 quantiles,
q = (k + ½)/1000, between our quantiles and those of the true weighted lognormal mixture, floored at 0.4 nm
(`tem_cnt_data/score.py`, reproduced to its printed precision in `evaluation/truth.py`). The agent may use only
the reactor log line and what the simulated microscope shows. Every action costs instrument time.

## What the specimens look like (training analysis)

* Tubes lie flat on holey carbon (500 nm holes, 1.4 µm pitch) at **0.06–1.5 objects/µm²**. The density is
  modulated by a lognormal clumping field (σ = 1, ~15 µm correlation). A 100 kx frame (102 nm) is usually empty,
  so the specimen has to be searched.
* Diameter kinds: SW/DW tubes (≈1–2.5 nm) bundle in 30–70% of cases. Thick MW tubes (3–8 walls, 3–20 nm) never
  bundle. The dominant diameter ≈ 0.85 × catalyst size, and multimodal mixtures are common.
* Measured costs: one acquisition takes exactly one exposure (0.5 s at survey, 1 s at zoom). Stage moves take
  0.1 s plus distance / (100 µm/s).

## A. Reactor-informed Bayesian prior (`bayesian/prior.py`)

Hypotheses are (template j, shift ε). Each of the 33 training syntheses is a template, a weighted lognormal
mixture of its kinds. It is transported to the new reactor log by a log-scale shift
δ = β·ln(cat_new/cat_j) + ε, with ε ~ N(0, τ²) on a grid. The prior weight is a Gaussian kernel in the
standardized reactor features (ln catalyst, T, feed, time) times the ε prior. The posterior uses per-tube
measurement noise convolved into every kind; tube weights combine confidence and inverse detection probability,
renormalised so that they do not inflate the evidence count.

**W1-optimal point estimate.** Under the score's loss (mean |Q̂(q) − Q(q)|), the Bayes estimate is the
**pointwise posterior median of the quantile function**, not the quantile function of the predictive mixture.
We compute it exactly over all hypotheses.

**Blend with the data.** The final estimate is a Dirichlet-process-style blend
Q̂ = (1−λ)·Q_param + λ·Q_emp with λ = n_eff/(n_eff+α), where Q_emp is the IPW-weighted empirical quantile
function. α is tuned on training traces.

Leave-one-out on the 33 training syntheses (β, bandwidths, τ by grid): **prior-only W1 = 0.550 nm mean,
0.320 nm median.** The error is concentrated in large or multimodal MW samples (S21 2.84 nm, S3 2.80 nm). That is
exactly where measurement helps most, and where tubes are easiest to see.

## B. TEM controller (`simulator/controller.py`, `simulator/session.py`)

Only real `temtwin` operator calls are used. The beam (C2) is calibrated per magnification from the console's
`obs.radius`, choosing the most converged beam that still covers 1.15× the field-of-view half-diagonal. The
pixel size is read from `obs.dx` and checked against 20 µm/mag. Imaging settings were chosen by inspecting real
frames:

| setting | mag | dx | focus | exposure | role |
|---|---|---|---|---|---|
| survey | 20 kx | 1.0 nm | −4 µm | 0.5 s | find tubes; measure thick ones |
| zoom | 100 kx | 0.2 nm | −0.3 µm | 1.0 s | measure walls |
| zoom_hi | 200 kx | 0.1 nm | −0.15 µm | 1.0 s | thin tubes, bundles |

Both microscopes behind the agent drive the real simulator. *Live* uses the simulator's clock. *Replay* serves
real frames from a shared per-specimen cache (acquiring missing ones live) and charges the measured cost model, so
all strategies are compared on identical specimen observations.

## C. CNT Vision (`vision/`, `diameter/profile_model.py`)

1. Flat-field normalization; robust noise from the Laplacian MAD.
2. Candidates: Hessian dark-ridge strength at 6 scales (0.45–12 nm), skeleton, probabilistic Hough →
   straight **chunks**. Curved tubes become chains of chunks; at a crossing, each chunk follows one direction.
3. Physics fit per chunk: perpendicular profiles every pixel, FFT-aligned and averaged, then fitted with the
   **projected-annulus model**. A tube is an annulus (r_o, r_i) whose projected chord thickness is
   t(u) = 2√(r_o²−u²) − 2√(r_i²−u²). The image is I = b₀ + b₁u + A·(t∗G_s) + B·(t∗G_s)″, the last term being the
   defocus (Fresnel) fringe. Linear parameters are solved by batched normal equations over a grid of
   (c, r_o, r_i, s), with batched local refinement.
4. Features: fit parameters, hole-edge statistics (texture/brightness asymmetry: vacuum on one side), context
   (covered by a wider parallel tube = its wall band; parallel neighbours = bundle), and wall-pair merges
   (two bands with a lumen = one MW tube).
5. **Learned acceptance and calibration** (gradient boosting). These were trained on 726 frames from the 33
   training samples, labelled against truth, with 5-fold GroupKFold by synthesis.
6. Suppression inside wider tubes; linking chunks into tubes; flags `bundle_suspect`, `ambiguous`, `short`;
   confidence.

Held-out (by synthesis) tube-level performance:

| imaging | tubes | false positives | median abs. error | robust rel. spread |
|---|---|---|---|---|
| survey 20 kx | 633 | 0.9% | 0.24 nm | 2.6% |
| zoom 100 kx | 415 | 0.2% | 0.12 nm | 3.8% |
| zoom 200 kx | 130 | 0% | 0.11 nm | 2.6% |

**Limits, stated plainly.** Bundles of thin tubes are the hard case. At 20 kx, a bundle of 1–1.5 nm tubes
measures as one 3–5 nm object (+2.2–3.4 nm bias). At 100 kx, bundle members read +0.47 nm high; at 200 kx,
+0.1 nm. Therefore:

* survey diameters < 6 nm are **not** used as diameter evidence (they are zoom candidates only);
* bundle suspects get an inflated sd and a lower weight;
* thin candidates favour 200 kx.

Recall is strongly diameter-dependent (≈90% above 7 nm; 5–25% below 2.5 nm, mostly because of bundles). Logistic
recall curves per imaging setting give inverse-probability weights.

## D. Distribution-aware active acquisition (`active_learning/`)

State: the posterior, the unique-tube population (stage coordinates; a tube seen in several frames, or continuing
across a tile border, is one tube that keeps its most precise measurement), the zoom candidates, and a
Gamma-Poisson spatial density model of tube counts over survey tiles (kernel ℓ = 4 µm).

Actions (all real controls):
* survey a lattice tile (0.5 µm pitch, ±40 µm);
* zoom on a candidate at 100 kx or 200 kx.

**Value of an action** = expected reduction of U, the expected W1 error of the reported estimate, per second of
instrument time (exposure + stage travel):

* U = (1−λ)·U_param + λ·U_emp, where U_param = Σ_h w_h·mean_q |Q_h − median_w Q| (posterior expected W1) and
  U_emp is the sampling error of the weighted empirical quantile function.
* *Survey tile*: UCB expected tube count × p_detect × preposterior value of one new tube measured with the
  survey noise. The tube diameter is drawn from the posterior predictive; the hypothesis weights are updated with
  the simulated measurement and U is recomputed.
* *Zoom on a candidate*: remove the candidate's coarse likelihood, draw its true diameter conditioned on the
  coarse value, simulate the fine measurement, and recompute U. This is computed for both magnifications.

The agent thereby learns, per sample, that big MW tubes already measured at survey are not worth zooming, while
thin or ambiguous candidates are. It also explores far tiles when the local density is low (clumping).

Baselines use the same loop and controls:
* *Random*: random tiles and random zooms.
* *Fixed*: square-spiral raster, zooming every detection, i.e. a manual protocol.
* *Greedy*: maximum expected tube count per second, plus zooming the individual tube with the largest
  measurement sd. Distribution-agnostic.
* *Reactor-only*: no acquisition.

## E. Adaptive stopping (`stopping/rules.py`)

The agent stops at the first of:
* a hard budget (time, frames, or dose per µm² cell);
* U ≤ u_target with the estimate stable (mean |ΔQ| < 0.03 nm over the last `patience` steps);
* the best action's value rate below `min_value_rate` for `patience` consecutive decisions.

It never stops before `min_tubes` evidence tubes, and never uses ground truth. Thresholds were selected on
training traces by minimising mean W1 + 0.002 nm/s × time (1 nm of W1 is worth 500 s of microscope time). In the
benchmark, the rule is replayed step by step on the logged quantities. It does not influence which action is
taken, so truncation is exact.

## F. Evaluation protocol

* Train (33): prior library, vision training, and all tuning (leave-one-out library; the vision fold that never
  saw that synthesis).
* Eval (25, other syntheses): one frozen run of every strategy, on identical cached real frames, with a fixed
  instrument-time budget. Random and autopilot use 2 seeds each.
* Recorded: W1 (mean, median, per sample), acquisitions, instrument time (acquisition vs stage travel), unique
  tubes, confidence, max dose, learning curves vs acquisitions and vs time, paired sign/Wilcoxon tests, and the
  time the autopilot needs to match the fixed protocol's final accuracy.
