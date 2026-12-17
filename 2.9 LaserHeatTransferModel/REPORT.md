# How does pulse width change laser heating in a TEM?
### Challenge 2.9: is a 9.2 mW, 300 µs pulse worth testing on WSeₓ/MoSe₂?

All numbers below are produced by `python run_analysis.py` (fixed seed, 20 000 Monte Carlo samples) and can be
found in `outputs/results/`. Temperatures are **model predictions**. Nothing in this report is read from image contrast.

---

## 1. Executive summary

| Case | Power | Pulse width | Absorbed energy¹ | End-of-pulse temperature² |
|---|---:|---:|---:|---:|
| Graphene (S1 setting) | 9.2 mW | 10 ms | 5.0–6.4 µJ | **337–472 K** (median 381 K) |
| MoSe₂ (S2 setting) | 9.2 mW | 10 ms | 7.5–9.5 µJ | **478–633 K** (median 545 K) |
| MoSe₂ (shorter pulse) | 9.2 mW | 300 µs | 0.22–0.29 µJ | **411–518 K** (median 456 K) |

¹ Absorbed within the beam's 1/e² footprint (86.5 % of the beam), using the reported power as the nominal power.
Incident energy is 92 µJ (10 ms) and 2.76 µJ (300 µs).
² 5–95 % range, starting from 298 K, one isolated pulse.

* **The short pulse is not 33× cooler.** It carries 33× less energy, but the 300 µs pulse is predicted to reach
  **59–70 % of the 10 ms temperature rise** on MoSe₂ (correlated draws, median 64 %). The reason is that heat leaks
  away during the long pulse: the 10 ms pulse is already ≈92 % of the way to steady state.
* **MoSe₂ runs much hotter than graphene at the same power.** Two effects add up: more absorption (precursor +
  MoSe₂ ≈ 10.7 % vs ≈ 7.2 %) and much lower in-plane conductance of MoSe₂. The graphene rise is 18–64 % of the MoSe₂
  rise (median 34 %).
* **Recommendation: yes, test it.** 9.2 mW / 300 µs puts the MoSe₂ film into the same predicted temperature band as the
  graphene film at the published setting (where layered order was observed). The thermal dose (∫ΔT dt) is ≈33×
  smaller. Run it as the first rung of a short **power ladder at 300 µs (9.2 → ≈15 mW)**. The top rung is predicted
  to match the 10 ms MoSe₂ peak, which cleanly separates peak temperature from time at temperature (§10).
* **Main uncertainty:** the CW data fix the conductance G but **not** the heat capacity or time constant τ. The
  short-pulse temperature depends on τ. A physics-based radial model narrows it, but one direct measurement would
  settle it (§11).

## 2. Scientific background

Liu et al. (ACS Nano 15, 8638, 2021) crystallised amorphous WSeₓ films on graphene and on MoSe₂ inside a TEM, using
10 ms pulses of a 785 nm laser in a power staircase (5 pulses per step at 0.5 Hz). The film temperature is not
measured during the pulses. A thin film on a holey SiNx grid heats up and cools down on timescales set by its heat
capacity and by how quickly heat escapes laterally to the grid frame. Shortening the pulse lowers the energy
deposited, but the peak temperature falls by much less if the film approaches steady state well within the pulse.
Whether it does is the question here.

## 3. Dataset

| File | Content | Used for |
|---|---|---|
| `published-exposure-metadata.csv` | 12 records (S1-a…f graphene, S2-a…f MoSe₂). S1-c/S2-c = 9.2 mW, 10 ms, 0.5 Hz, 5 pulses/step, 785 nm, spot 3.7 × 5.2 µm (1/e² radii), 40° tilt, 200 nm holey SiNx (2.5 µm holes, 4.5 µm pitch, 0.5 mm window), absorptance: graphene 2.3 %, MoSe₂ 5–7 %, WSeₓ 5 %, SiNx 0.02 % | all geometry and optical inputs |
| `figure-s10-cw-mose2-eels.csv` | 7 digitised A-exciton EELS peak energies vs CW power, bare suspended MoSe₂, 77 K mount | CW calibration and cross-check |
| `figure-s5-pulse-schedule.csv` | 46 power steps; step 16 = 9.2 mW, pulses 76–80 | protocol context |
| `movie-frame-pulse-map.csv` | frame → power label/pulse for both movies (409 rows) | 9.2 mW frames = 76–80 in both movies |
| `start-here.html` | task, 17 K/mW benchmark, movie links | cases, T₀ = 298 K |
| Movies S1/S2 (downloaded from figshare) | H.264, 678 × 678 px, 4 fps, 231 / 178 frames, burned-in power labels and scale bars | annotated frames |

**Not in the dataset, and never invented:** specimen-plane power and measured temperatures (both columns empty),
image pixel size (the column is empty, so it is taken from the burned-in scale bars), precursor thickness, heat
capacity / τ, hole-lattice symmetry, and any thermal calibration for graphene.

## 4. Physical model

**Absorbed power.** Elliptical Gaussian beam,
I(x,y) = 2P/(π wₓ w_y) · exp(−2x²/wₓ² − 2y²/w_y²), integrated numerically over an elliptical ROI.
The primary ROI is the beam's own 1/e² ellipse (fraction 0.8647, equal to the analytic 1 − e⁻²). The secondary ROI is
one 2.5 µm suspended hole centred on the beam (fraction 0.149). Sequential layer absorption, A = 1 − Π(1 − Aᵢ),
area-weighted over film on holes and film on the SiNx web, gives P_abs = P · f_ROI · A.
The reported ellipticity (5.2 · cos 40° = 3.98 ≈ 3.7 µm) is consistent with a round beam projected onto the tilted grid,
so the reported radii are taken as the footprint on the specimen.

**Lumped heat balance (validated model).** C dΔT/dt = P_abs(t) − G ΔT with τ = C/G. For a rectangular pulse:
ΔT(t) = (P_abs/G)(1 − e^(−t/τ)) during the pulse, then exponential decay. It is solved both analytically and with an
implicit Radau integrator (max step t_p/1000, i.e. 0.3 µs for the 300 µs pulse).

**Calibration logic.**
* G for bare MoSe₂ = f_ROI · A_MoSe₂ / R_cw. The geometric ROI fraction and the unknown laser-to-specimen transmission
  **cancel** in every MoSe₂ prediction, because the CW and pulsed runs share the beam and grid. The MoSe₂ predictions
  are therefore insensitive to the beam radius.
* Precursor/MoSe₂ stack: G_stack = g_tr · G_bare, with g_tr ∈ [0.8, 1.2] (assumption). The precursor adds parallel
  conduction; starting at 298 K rather than 77 K lowers k.
* Graphene: G_gr = κ · G_stack. κ is the ratio of in-plane sheet conductances along the dominant heat path
  (SiNx web + film), giving **κ = 1.03–4.2** from literature conductivities. A hole-limited path would give κ up to 64;
  that case is kept as a sensitivity scenario.
* τ: see §6.

**Radial model (stretch goal, §9).** An axisymmetric, two-zone finite-volume model (suspended film over the hole, plus
the homogenised perforated SiNx + film membrane out to the Si frame at r = 250 µm). It is solved exactly in time by
eigendecomposition.

## 5. Input parameters and sources

The full table with provenance is in `outputs/results/parameters.csv`. Key entries:

| Parameter | Value (range) | Kind | Source |
|---|---|---|---|
| T₀ | 298 K | dataset | start-here |
| P (reported, nominal on-power) | 9.2 mW | dataset | S1-c, S2-c |
| wₓ, w_y | 3.7, 5.2 µm (±10 % assumed) | dataset | S1-c |
| A graphene / MoSe₂ / WSeₓ / SiNx | 2.3 % / 5–7 % / 5 % (±1 pt) / 0.02 % | dataset | S1-c, S2-c |
| Grid | 200 nm SiNx, 2.5 µm holes, 4.5 µm pitch, 0.5 mm window | dataset | S1-c |
| R_cw | 17 K/mW, range **12.8–19.9 K/mW** | benchmark + EELS fit | start-here; slope 95 % CI and low-power subset |
| k SiNx | 3 (2–4) W m⁻¹K⁻¹ | literature | Ftouni 2015 |
| k graphene (CVD, with overlayer) | 600 (160–2500) W m⁻¹K⁻¹ | literature | Jang 2010, Seol 2010, Cai 2010 |
| k MoSe₂ | 40 (20–60) W m⁻¹K⁻¹ | literature | Zhang 2015 |
| WSeₓ thickness, k | 2 (1–5) nm, 0.5 (0.1–1) W m⁻¹K⁻¹ | **assumption** | not in dataset |
| g_tr | 1.0 (0.8–1.2) | assumption | see §4 |
| Hole lattice | square, open fraction 0.242 | assumption | symmetry not given |

## 6. Calibration and validation

All automated checks pass (`outputs/results/validation.json`, `pytest tests`: 12/12).

| Check | Result |
|---|---|
| **Zero power** | ΔT ≡ 0 exactly in analytic, numerical and radial solvers. T stays at 298 K. |
| **Numerical vs analytic** | max error 1.3 × 10⁻¹⁰ of ΔT_ss for τ from 20 ns to 15 ms and both pulse widths; no overshoot, no negative ΔT |
| **Time-step convergence** | error falls monotonically: 6 × 10⁻¹¹ (t_p/50) → 5 × 10⁻¹⁶ (t_p/1600) |
| **Energy conservation** | E_abs = CΔT_end + ∫GΔT dt to 1.4 × 10⁻⁷ |
| **Energy identities** | E_abs = P_abs t_p; P_abs < P; ratio 10 ms/300 µs = 33.33 |
| **Laser integral** | 1/e² ellipse 0.86466 (analytic 1 − e⁻²), whole plane 1.00000 |
| **Radial solver** | uniform clamped-disc analytic solution reproduced to 1 × 10⁻⁵ |

**CW reference: what is fitted and what is checked.**
* **Fitted:** G_eff for bare MoSe₂, so that the model gives 17 K/mW of reported power. The model reproduces 17.0 K/mW
  by construction. This is a fit, not a validation.
* **Independent checks:**
  1. The EELS peak shift is linear in power: −5.78 ± 0.38 meV/mW, R² = 0.979, as a lumped linear model requires.
  2. 17 K/mW implies |dE/dT| = **0.34 meV/K**, inside the 0.28–0.45 meV/K literature range for the monolayer MoSe₂
     A exciton.
  3. Read as heating limited by the suspended hole, the fitted G implies k_MoSe₂ ≈ 32 W m⁻¹K⁻¹, inside the
     literature range.
  4. The radial model with literature properties and no fit predicts **126 K/mW**, 7.4× the measurement. This means
     the delivered power, the absorptance or the heat sinking differs from nominal by that factor. The radial model
     absorbs it into one fitted scale factor, η = 0.134 (0.085–0.18 over the parameter box).
* **Limits of transferring the bare-MoSe₂ reference:** the CW sample had no precursor, sat on a 77 K mount, and was
  measured under CW rather than pulsed light. MoSe₂ absorption at 785 nm sits near the A-exciton resonance, so it
  shifts with temperature. Precursor conduction and k(T) are lumped into g_tr; the absorptance shift is not modelled.

**Identifiability.** A steady-state measurement constrains only G·(1/absorbed power). It says nothing about C.
Physical limits on τ, from fundamental thermal modes with literature properties:

| Heat path | τ (MoSe₂ stack) |
|---|---|
| film-limited (heat stays in the suspended film, cold SiNx rim) | 19–260 ns |
| beam-scale diffusion in SiNx | 1.8–4.8 µs |
| window-limited (whole 0.5 mm window) | 5.7–15.5 ms |

The radial model shows the real response is **not single-exponential**. The beam region heats within microseconds,
then the temperature creeps up logarithmically as heat spreads through the SiNx. Its end-of-pulse fraction of
steady state is **F = 0.51–0.67 at 300 µs** and **0.87–0.96 at 10 ms**. The headline ranges use an effective τ,
matched to each pulse width so that it reproduces that F range (0.27–0.42 ms for 300 µs; 3.1–5.0 ms for 10 ms). The
fully non-identified envelope (τ log-uniform over the whole bracket) is reported alongside it (§8).

## 7. Results for the three cases

| | Graphene 10 ms | MoSe₂ 10 ms | MoSe₂ 300 µs |
|---|---:|---:|---:|
| Stack absorptance (footprint) | 6.2–8.2 % | 8.8–12.6 % | 8.8–12.6 % |
| Absorbed power, footprint (median) | 0.57 mW | 0.85 mW | 0.85 mW |
| Absorbed energy, footprint (median) | 5.7 µJ | 8.5 µJ | 0.26 µJ |
| Absorbed energy, imaged hole only | 0.99 µJ | 1.47 µJ | 0.044 µJ |
| G_eff (median) | 6.6 µW/K | 3.2 µW/K | 3.2 µW/K |
| Effective τ (radial-matched) | 1.7–4.9 ms | 3.1–5.0 ms | 0.27–0.42 ms |
| Steady-state rise ΔT_ss (5–95 %) | 41–181 K | 196–363 K | 196–363 K |
| Fraction of steady state reached | 0.87–1.00 | 0.87–0.96 | 0.51–0.67 |
| **End-of-pulse T (5–95 %)** | **337–472 K** | **478–633 K** | **411–518 K** |
| Initial cooling rate (median) | 28 K/ms | 63 K/ms | 470 K/ms |
| Time to cool to 10 % of the rise | 4–11 ms | 7–11 ms | 0.6–1.0 ms |
| Thermal dose ∫ΔT dt (median) | 0.87 K·s | 2.7 K·s | 0.08 K·s |

* **Substrate:** at the same pulse, MoSe₂ absorbs about 1.5× more (5–7 % vs 2.3 % substrate absorptance) and conducts
  heat away less well (κ > 1). The graphene prediction depends most on κ (Spearman ρ = −0.89). If heat escaped mainly
  through the graphene inside the hole (hole-limited κ), graphene would sit at 301–437 K.
* **Pulse width:** shortening the pulse 33× lowers the MoSe₂ rise by only ~36 %. The film reaches more than half its
  steady state within 300 µs. Cooling after the short pulse is about 7× faster, because only the region near the
  beam has heated.
* The energy-scaling estimate (ΔT ∝ E) would give a rise of ≈8 K for 300 µs, which is wrong by about 20×. This is
  checked in `tests/test_validation.py::test_short_pulse_not_scaled_by_energy`.

## 8. Temperature curves and uncertainty

Figures (`outputs/figures/`):
* `fig1`–`fig3`: the three cases, with median, 25–75 % and 5–95 % bands, the laser-on period shaded, and the radial
  model as a dashed cross-check.
* `fig4`: all three cases on linear and log time.
* `fig5`: (a) end-of-pulse distributions; (b) end temperature vs τ, showing the non-identifiability.
* `fig6`: sensitivity to G, C and absorptance, with Spearman ranks.
* `fig7`: CW validation.
* `fig8`: radial profiles.

**What drives the MoSe₂ range** (Spearman ρ, 300 µs): R_cw +0.62, g_tr −0.56, τ_eff −0.39, A_prec +0.23, A_MoSe₂ −0.21.
The MoSe₂ absorptance partly cancels: a higher A_MoSe₂ raises P_abs but also raises the G inferred from the CW
benchmark (fig6d).

**Why the ranges overlap.** The 300 µs MoSe₂ range (411–518 K) overlaps both the graphene 10 ms range (337–472 K)
and the bottom of the MoSe₂ 10 ms range (478–633 K). Most of the spread (R_cw, g_tr, absorptance) is **shared**
between the two MoSe₂ cases, so their *ratio* is much tighter than either absolute value. The 300 µs rise is
0.59–0.70 of the 10 ms rise in the same draw. The ranking MoSe₂ 10 ms > MoSe₂ 300 µs is therefore robust, even though
the marginal ranges overlap.

**The priors are not all equally well founded.**
* Data-derived: R_cw (from the EELS fit) and the absorptance ranges (from the metadata).
* Literature-derived: κ, and the τ bracket from material properties.
* Model-derived: τ_eff (radial model).
* Assumed: g_tr and the ±1 %-point precursor absorptance.

The 5–95 % values are percentiles of these priors, not frequentist confidence intervals. §13 shows how the absolute
ranges move when g_tr is widened; the 300 µs/10 ms ratio does not.

**If τ is left completely unconstrained** (log-uniform over film- to window-limited), the 300 µs end temperature
widens to 308–648 K, while the 10 ms case barely moves (477–658 K). The short pulse is the case that needs a τ
measurement.

## 9. Stretch goal: center-to-edge temperature difference

The radial model is kept separate from the validated lumped model. Settings: Gaussian beam with w_eq = √(wₓw_y) =
4.39 µm; heated region = the 2.5 µm suspended hole (r ≤ 1.25 µm) inside a perforated-SiNx membrane (2-D
Maxwell-Garnett k_eff); edge boundary condition T = 298 K at r = 250 µm; scale factor η fitted to the CW benchmark;
literature k and c_v (§5). The ranges below come from all 32 corners of the parameter box (k_SiNx, c_SiNx, k_MoSe₂,
k_graphene, t_prec), with η refitted for each corner.

At the end of the 300 µs MoSe₂ pulse:
* **beam centre − hole edge: 61 K** (range 30–132 K)
* beam centre − beam 1/e² radius: 92 K

The in-hole gradient forms within ~1 µs, so it is **the same in kelvin as at 10 ms**. As a fraction of the rise it is
larger, ≈38 % vs ≈24 %. On graphene the in-hole gradient is only about 5 K.

**Effect on the recommendation:** it does not change the go/no-go. It does mean the imaged area must be at the hole
centre and beam centre, with beam position logged. Otherwise a few hundred nm of misalignment changes local T by tens
of K, a bigger relative effect at 300 µs.

## 10. Annotated TEM regions at 9.2 mW

`outputs/annotated_frames/S1_graphene_9p2mW_annotated.png` and `S2_MoSe2_9p2mW_annotated.png`.
The 9.2 mW frames are 76–80 in both movies (frame map). The representative frame is the most fringe-coherent frame
of that block: S1 frame 78 (19.5 s) and S2 frame 79 (19.75 s). Pixel size comes from the burned-in scale bars:
S1 5 nm = 168 px → 29.8 pm/px (20.2 nm field); S2 10 nm = 169 px → 59.2 pm/px (40.1 nm field).
The ROI (side = FOV/5) is picked automatically: it is the window where fringe coherence (structure-tensor
orientation order of the 0.25–1 nm band) increased most relative to the 0 mW frame, registered by phase correlation.

**Direct observations**
* *S1 graphene.* Frame 0 shows isotropic, amorphous-type speckle. At 9.2 mW the field contains small domains with
  lattice fringes and curved, dark, double-line features. In the ROI, fringe coherence rises from 0.17 to 0.35. The
  ROI power spectrum peaks at **0.67 nm**, consistent with the ~0.7 nm in the worked example, and a new peak appears
  at **0.28 nm** that is absent at 0 mW.
* *S2 MoSe₂.* Frame 0 shows speckle plus dark particles. At 9.2 mW lattice fringes extend across most of the field,
  and faceted light/dark domains appear. The dark particles stay in place (registration shift < 0.3 px) and gain
  bright Fresnel rings. In the ROI, coherence rises from 0.35 to 0.59, and the **0.26 nm** lattice peak grows from 6.5×
  to 10.6× background. That peak is weakly present at 0 mW, so part of it is probably the MoSe₂ substrate lattice.

**Interpretation (not measured)**
* 0.67 nm is close to the WSe₂ interlayer spacing (≈0.65 nm). This suggests edge-on layered WSe₂ on graphene: short,
  curved layers, i.e. local layered order without a common orientation.
* 0.26–0.28 nm is close to {100} of WSe₂/MoSe₂ (≈0.28 nm). The 0.26 nm value in S2 may reflect projection under tilt
  or scale-bar rounding. On MoSe₂, the large aligned fringe domains are consistent with crystallisation guided by
  the substrate (van der Waals epitaxy), as argued in the original paper.
* Both films show order after the 9.2 mW step, which is after 80 cumulative pulses. The model puts the graphene film
  ≈160 K cooler than the MoSe₂ film at that step. If both predictions hold, how much order forms is **not** a
  monotonic function of peak temperature across substrates. Nucleation and the substrate template matter, so
  crystallinity cannot be used as a thermometer. A whole-field coherence index (fig9) also fluctuates with focus and
  drift and shows no monotonic trend with power, which illustrates the same point.

## 11. Recommendation and follow-up experiment

**Is 300 µs at 9.2 mW worth testing on MoSe₂? Yes.** The case for it:
1. Its predicted peak, 411–518 K, is not negligible. It lies inside the band where the graphene film ordered at the
   published setting, and below the MoSe₂ 10 ms peak.
2. It delivers ≈33× less energy and thermal dose, with cooling ≈7× faster. Time-activated side processes (Se loss,
   diffusion, coarsening, beam/laser damage of MoSe₂) should drop accordingly. We do *not* assume a lower temperature
   crystallises better: kinetics need time too. That is why a ladder is needed rather than a single point.
3. It is the experiment that best separates *peak temperature* from *time at temperature*, which the existing
   staircase data mix together.

**Proposed experiment: 300 µs power ladder on WSeₓ/MoSe₂.**
* Pulse: 300 µs, rectangular, 0.5 Hz, 5 pulses per step (as published).
* Power: 9.2, 10.5, 12, 13.5 and 15 mW. Model: 9.2 mW / 0.64 ≈ 14.4 mW matches the 10 ms MoSe₂ peak. The top of the
  ladder therefore gives equal peak with 33× shorter dwell.
* Hold constant: same grid type and hole size, beam spot and alignment (beam centred on the imaged hole, position
  logged), tilt, a fresh area for each ladder, the same precursor batch and thickness, the same electron dose rate,
  magnification and defocus, the same frame timing (one frame per pulse), and starting temperature 298 K.
* Measure: an HRTEM frame after every pulse; FFT/SAED for d-spacings and orientation relative to the MoSe₂ lattice;
  fraction of the field with coherent fringes, domain size, and an aligned-domain fraction; damage indicators (hole
  formation, MoSe₂ lattice loss, Se-loss contrast); and specimen-plane laser power with a power meter.
* Success: aligned crystalline WSe₂ domains (FFT spots co-oriented with MoSe₂) at a power ≤ 15 mW, with domain size
  and coverage at least as large as the published 9.2 mW / 10 ms result, and no extra damage. If order appears only
  at the rung predicted to match the 10 ms peak, peak temperature controls the process. If it appears earlier, or is
  better at lower dose, short pulses are advantageous.
* Controls: one 10 ms / 9.2 mW step on the same grid as an internal reference, and one 300 µs ladder on graphene.

## 12. One measurement that could change the recommendation

**End-of-pulse temperature of the actual WSeₓ/MoSe₂ stack during a single 300 µs, 9.2 mW pulse.** This could be
gated EELS (or PL) A-exciton thermometry in the last ~50 µs of the pulse, calibrated against the CW slope.
* It measures the product of G_stack and F(300 µs), the two largest uncertainties (Spearman ρ up to 0.6), directly.
* If it shows ΔT ≲ 100 K (τ much longer than the radial model predicts), 9.2 mW / 300 µs is too cold to be worth a
  step, and the ladder should start at ≈15 mW.
* If ΔT ≈ the 10 ms value (τ ≪ 300 µs), 9.2 mW is already an equal-peak, low-dose experiment, and the ladder should
  go *down* in power.

## 13. Model limitations

* **One temperature node.** The real response is multi-timescale, as the radial model shows. Single-τ curves
  misrepresent the shape of the cooling tail; for 300 µs, the radial model cools faster at first and then has a long
  tail.
* **Calibration transfer.** The CW reference is bare MoSe₂ at a 77 K mount, not the precursor stack at 298 K
  (handled by g_tr ± 20 %).
* **Absorptance.** Absorptances are estimates at normal incidence with independent layers: no interference,
  reflection, polarisation or 40° tilt correction. They are also taken as temperature-independent, although MoSe₂
  sits near the A-exciton resonance at 785 nm. The precursor's absorptance will change as it crystallises.
* **Graphene is uncalibrated** (κ from literature). Its range is the least certain of the three.
* **Pulses and power.** Ideal rectangular pulse at the reported power. Specimen-plane power is unknown; it cancels for
  MoSe₂ but not in absolute absorbed energies.
* **Pulse history.** One isolated pulse, as specified. At 0.5 Hz the film fully cools between pulses (τ ≤ 15 ms ≪ 2 s),
  so there is no thermal accumulation, but the structural history (80 prior pulses) is not modelled.
* **Neglected physics: latent heat** of crystallisation is neglected.
* **Neglected physics: radiation.** It is negligible at the hole scale, but **not** at the membrane scale. With
  emissivity 1, the warm SiNx region (hundreds of µm) would radiate an estimated 40–60 % of the absorbed power.
  * The calibrated lumped G includes radiation implicitly (linearised), because it is fitted to the measured CW
    response.
  * In the radial model, a linearised radiation test changes little. At ε = 1 (upper bound), F(300 µs) goes from
    0.58 to 0.63, and the MoSe₂ 300 µs rise from 161 to 173 K. At a realistic ε ≈ 0.1 it goes from 0.58 to 0.59.
  * Neglecting radiation therefore biases the short-pulse estimate slightly *low*, i.e. it is conservative.
  * Radiation's T⁴ nonlinearity above the calibration range is not modelled.
* **Transfer factor g_tr ∈ [0.8, 1.2] is an assumption.** The EELS shift is slightly superlinear (quadratic term
  −0.084 meV/mW²). That could mean G falls with T, or that dE/dT rises with T; the data cannot separate the two.
  * Widening g_tr to [0.6, 1.2] raises the upper bounds: MoSe₂ 10 ms to 484–719 K, MoSe₂ 300 µs to 415–572 K,
    graphene to 340–504 K.
  * [0.8, 1.5] lowers them: 446–618 K, 391–506 K and 331–456 K.
  * The **300 µs/10 ms rise ratio stays 0.59–0.70 in every variant**, because G cancels. The recommendation rests on
    that ratio. The absolute temperatures depend on this assumption.
* **The radial η is fitted with room-temperature conductivities** to a CW experiment on a 77 K mount. The 77 K
  condition enters only as a temperature *rise* per mW: no model run starts from 77 K, and every pulsed run starts at
  298 K.
* **Movie analysis.** Image metrics are contrast proxies affected by defocus, drift and compression. The S1
  registration is weak (phase-correlation response 0.08).

## 14. References

1. C. Liu et al., "Understanding substrate-guided assembly in van der Waals epitaxy by in situ laser crystallization
   within a transmission electron microscope", *ACS Nano* **15**, 8638–8652 (2021), doi:10.1021/acsnano.1c00571;
   Supporting Information Note S1, Figs. S5 and S10; Movies S1/S2 (figshare, CC BY-NC 4.0).
2. Beam-radius reference linked in start-here.html: par.nsf.gov/servlets/purl/10084719.
3. H. Ftouni et al., *Rev. Sci. Instrum.* **86**, 114901 (2015): thermal conductivity of SiNx membranes.
4. W. Cai et al., *Nano Lett.* **10**, 1645 (2010): suspended CVD graphene.
5. J. H. Seol et al., *Science* **328**, 213 (2010): supported graphene.
6. W. Jang et al., *Nano Lett.* **10**, 3909 (2010): encased graphene.
7. X. Zhang et al., *ACS Appl. Mater. Interfaces* **7**, 25923 (2015): monolayer MoSe₂ thermal conductivity.
8. S. Tongay et al., *Nano Lett.* **12**, 5576 (2012); A. Arora et al., *Nanoscale* **7**, 10421 (2015): temperature
   dependence of MoSe₂ excitons.
