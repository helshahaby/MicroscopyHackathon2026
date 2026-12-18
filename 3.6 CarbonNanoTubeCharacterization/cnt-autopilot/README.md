# CNT AUTOPILOT
### Autonomous Carbon Nanotube Characterization — ML for Microscopy Hackathon, Challenge 3.6

CNT Autopilot drives the official **tem_sim** transmission-electron-microscope twin (`temtwin` Python API) to
estimate the outer-diameter distribution of carbon nanotubes in a specimen. It aims to minimise the official
1-Wasserstein score while spending as little simulated microscope time as possible. Its components:

* a **reactor-informed Bayesian prior** over diameter distributions, learned from the 33 training syntheses;
* a **physics-based + learned vision engine** that finds tubes in real simulated frames and measures their outer
  diameters from the projected-annulus cross-section;
* **distribution-aware active acquisition**: each possible action (survey a tile, zoom on a tube at 100 kx or
  200 kx) is scored by the preposterior expected reduction of the W1 error, per second of instrument time;
* **uncertainty-aware adaptive stopping**, which never uses ground truth.

### Results (reduced benchmark, 60 s budget, W1 in nm, mean / median)

| | Train subset, 7 samples (also the tuning set) | **Held-out eval subset, 6 samples** |
|---|---|---|
| Reactor-log prior (no imaging) | 1.281 / 1.064 | **0.271** / 0.216 |
| Fixed raster | 2.052 / 0.942 | 0.362 / 0.192 |
| Random / greedy | 1.804 / 1.158 · 1.806 / 0.942 | not run |
| **Autopilot, adaptive stop** | **0.694** / 0.670 (42.6 s) | 0.290 / **0.151** (35.5 s) |

On the held-out subset, the autopilot is 0.07 nm better than the fixed raster on average, using 41 % less instrument time.
It wins on only 2 of 6 samples, though, and on these (all unimodal) held-out samples it is not better than the reactor-log prior.
Its clear gains on training come from multimodal samples. With n = 6–7, no difference is significant.
The subsets are listed in `outputs/REDUCED_PLAN.md`; the full 33 + 25-sample benchmark is future work.

Full report: [`outputs/report/REPORT.md`](outputs/report/REPORT.md) (eval) and `outputs/report/REPORT_train.md`. The method is
in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md); the 2-page summary is `docs/TECHNICAL_DOCUMENTATION.pdf`.

---

## 1. What the simulator actually offers (inspected, not assumed)

| | |
|---|---|
| Python API | `temtwin.open(scene, samples=[toml], seed, n)` → `(Instrument, Truth)`; `Instrument.set/get/console/acquire/move_to/wait/exchange` |
| Frames | `Frame.data` float32 `[n, n]` in electrons/pixel, `Frame.dx` = console `obs.dx` (m/px) = 20 µm / mag; `Frame.t`, `.exposure`, `.controls`, `.console` |
| Controls used | `mag`, `obj.focus`, `c2` (intensity), `exposure`, `stage.x/y` (via `move_to`); `ht` stays at 200 kV |
| Console readouts used | `obs.stage_x/y`, `obs.dx`, `obs.radius` (beam radius → automatic C2 calibration), `obs.dose_rate`, `obs.dose_here` |
| Time | every action costs instrument time: an acquisition = one exposure (measured), the stage drives at 100 µm/s (0.05 s polling) |
| Not used by the agent | `Truth` (tubes, true view position, faults): only the offline oracle in `evaluation/` touches it |
| Not accessible / not used | 3D console (`show`, `live`: needs the `tem-view` binary); STEM/diffraction/EELS modes (not needed); `fault.*` (experimenter only) |

Two practical findings on Windows:

1. **The wgpu GPU path crashes** (access violation) at atomistic magnifications on this NVIDIA/Windows setup.
   `TEM_GPU=0` (the simulator's documented CPU fallback) is therefore set by our controller.
2. One official test (`test_the_console_shows_this_simulation...`) fails on Windows because it launches a POSIX
   `#!` script as a fake viewer. The other 7 official tests pass.

## 2. Installation

Requires Python ≥ 3.11 (tested 3.11.9), Rust ≥ 1.85 (edition 2024; tested 1.100), ~2 GB RAM per worker.

```bash
# layout: keep the official repositories separate from this project
mkdir ext && cd ext
git clone https://github.com/cab-ucf/tem_sim
git clone https://github.com/cab-ucf/tem_cnt_data
cd ..
```

**Windows** (no Visual Studio needed — the GNU toolchain ships its own linker):
```bash
curl -sSfL -o rustup-init.exe https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-gnu/rustup-init.exe
./rustup-init.exe -y --default-host x86_64-pc-windows-gnu --profile minimal
python -m venv .venv && .venv/Scripts/python -m pip install maturin numpy
CARGO_BUILD_JOBS=4 .venv/Scripts/python -m pip install ./ext/tem_sim/py        # builds temtwin (~5 min)
.venv/Scripts/python -m pip install -e "./cnt-autopilot[dev]" scikit-learn tabulate
```

**Linux / macOS**:
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
python3 -m venv .venv && . .venv/bin/activate
pip install maturin numpy && pip install ./ext/tem_sim/py
pip install -e "./cnt-autopilot[dev]" scikit-learn tabulate
```

Data location: `../ext/tem_cnt_data` relative to this folder, or set `CNT_DATA=/path/to/tem_cnt_data`.

## 3. Run

```bash
cd cnt-autopilot
streamlit run app.py                                         # the dashboard
python experiments/run_agent.py eval S7 autopilot --budget 60   # one autonomous session, decision log in the terminal
pytest -q -m "not sim"                                       # fast tests (~20 s)
pytest -q -m sim                                             # integration tests on the real simulator
```

## 4. Reproduce every number

All steps are scripts with fixed seeds; outputs land in `outputs/` and `models/`.

| step | command | uses |
|---|---|---|
| prior LOO tuning | `python experiments/prior_loo.py` | train truth |
| cost model | `python experiments/calibrate_costs.py` | live simulator |
| vision calibration frames | `python experiments/make_calibration_set.py S1 ... S33` | train samples + oracle |
| vision model | `python experiments/extract_chunks.py 3 && python experiments/train_vision.py && python experiments/fit_meas_noise.py` | train frames, GroupKFold by synthesis |
| prior library | written by `fit_library` → `models/prior_library.json` | train truth |
| training benchmark + tuning | `python experiments/benchmark.py --split train --samples S1 S2 S3 S21 S11 S12 S10 --autopilot-seeds 0 1 --random-seeds 0 --budget 60 --workers 2` then `python experiments/tune_on_train.py --write` | train only (leave-one-out prior, held-out vision fold) |
| **evaluation benchmark** | `python experiments/benchmark.py --split eval --samples S24 S18 S22 S8 S12 S13 --policies autopilot fixed --autopilot-seeds 0 --budget 60` then `python experiments/make_report.py --split eval --samples S24 S18 S22 S8 S12 S13` | eval, with the frozen `config/autopilot.toml` |

The 25 evaluation samples are used **only** for the final benchmark; nothing was tuned on them.

## 5. Repository structure

```
cnt-autopilot/
  app.py                       Streamlit dashboard (A setup · B live microscope · C vision · D agent · E results · F benchmark · G export)
  config/autopilot.toml        frozen configuration (prior, blend, stopping, imaging, benchmark seeds/budget)
  src/cnt_autopilot/
    data/samples.py            reactor-log parsing; the sample body is sealed (SpecimenText) and handed only to temtwin
    simulator/controller.py    TEMController around temtwin: imaging settings, C2 calibration, stage, action log
    simulator/session.py       Live / Replay microscopes (shared cache of real frames + measured cost model)
    vision/common.py           normalization, Hessian dark ridges, Hough chunks, profile sampling/alignment
    vision/measure.py          candidates → annulus fit → learned acceptance/calibration → suppression → linking → flags
    diameter/profile_model.py  projected-annulus cross-section model and its variable-projection fit
    diameter/calibration.py    detection probability and measurement noise per imaging setting
    diameter/population.py     unique tubes in stage coordinates, cross-frame dedupe, IPW weights
    bayesian/prior.py          reactor-informed template prior, posterior, W1-optimal quantile estimate
    bayesian/spatial.py        Gamma-Poisson spatial density of tubes (where to survey)
    active_learning/agent.py   the agent loop shared by every strategy
    active_learning/policies.py random · fixed · greedy · Bayesian autopilot
    active_learning/value.py   preposterior expected-W1-reduction (distribution-aware value of information)
    stopping/rules.py          adaptive stopping
    evaluation/                truth + official score (exact score.py reproduction), oracle, matching, benchmark, aggregation
    reporting/figures.py       figures (validated colour roles), annotated frames
  experiments/                 every script that produced a number
  models/                      prior library, vision model (+ per-fold models), detection & noise models
  tests/                       unit, integrity and simulator integration tests
  docs/                        methodology, demo script
  outputs/                     reports, benchmark runs, frame cache (generated)
```

## 6. Scientific integrity

* The agent sees only: the reactor log line, frames, console readouts, its own measurements.
  `TEMController` discards the `Truth` handle; `tests/test_integrity.py` statically checks that runtime packages
  never import `evaluation` (truth/oracle) and never read a sample body.
* Ground truth is used only offline: to build the training prior library and vision calibration (training
  samples), to tune on training samples (leave-one-out library, vision fold that never saw the sample), and to score.
* The evaluation benchmark was run once with the configuration frozen beforehand.
* Replay caveat: frames come from a shared cache of real simulator frames, so beam damage and contamination
  follow the path that first acquired a frame, not each policy's own path. At our doses (≤ ~5×10³ e/Å² per µm²
  cell, versus ~10⁶ for knock-on damage at 200 kV) this is negligible. Live mode has no such caveat, and
  `tests/test_simulator.py` checks that the replay clock matches the live clock.

## 7. Licences

`tem_sim` and `tem_cnt_data` are GPL-3.0-or-later. This project calls `temtwin` and is distributed under
**GPL-3.0-or-later** as well, which keeps it compatible. The official repositories are not vendored: they are
cloned into `../ext/`. Python dependencies (numpy, scipy, scikit-image, scikit-learn, OpenCV, pandas, matplotlib,
plotly, streamlit) are BSD/MIT/Apache-2.0, all GPL-compatible.
