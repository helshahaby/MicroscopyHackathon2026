# Pulse width and laser heating in a TEM — Challenge 2.9

Is a **9.2 mW, 300 µs** pulse worth testing on amorphous WSeₓ / MoSe₂, compared with the published
9.2 mW, 10 ms experiments on graphene (Movie S1) and MoSe₂ (Movie S2)?
(Liu et al., *ACS Nano* **15**, 8638 (2021).)

**Short answer:** yes. Use it as the first step of a power ladder at 300 µs. See [`REPORT.md`](REPORT.md).

## Run

```bash
pip install -r requirements.txt
python run_analysis.py                                   # full analysis, about 3 min
python run_analysis.py --power 12 --short-pulse-us 150   # any power / pulse width
python -m pytest -q tests                                # automated checks
python notebooks/build_notebook.py --execute             # rebuild + execute the notebook
```

The movies are not in the starter ZIP. If `data/raw/movies/` is empty, they are downloaded from the
figshare links given in `start-here.html`.

## Layout

```
data/raw/            starter package (unmodified) + movies/  (read-only inputs)
src/
  data_io.py         file loading, frame-to-power lookup, movie download
  parameters.py      every input with provenance: dataset / benchmark / literature / assumption
  laser_profile.py   elliptical Gaussian, power fraction in an elliptical ROI, sequential absorptance
  thermal_model.py   lumped model C dT/dt = P_abs - G dT: analytic + implicit numerical solution,
                     CW calibration of G, tau and kappa brackets, Monte Carlo
  radial_model.py    stretch goal: axisymmetric 2-zone conduction model (exact eigen-solution in time)
  validation.py      zero power, CW reference, energy conservation, time-step convergence, solver checks
  movie_analysis.py  OpenCV frame extraction, scale-bar calibration, fringe-coherence ROI, annotation
notebooks/           pulse_width_thermal_model.ipynb (+ build_notebook.py)
outputs/
  figures/           fig1–fig9 (temperature curves, comparison, uncertainty, sensitivity, CW, radial, movies)
  annotated_frames/  S1 / S2 annotated 9.2 mW frames
  results/           cases_summary.csv, summary_table.md, model_results.json, validation.json,
                     movie_analysis.json, parameters.csv, radial_corner_table.csv
run_analysis.py      single entry point
REPORT.md            submission report
```

## What is fitted and what is not

| Quantity | Status |
|---|---|
| G (effective conductance) | **calibrated**: the bare-MoSe₂ CW benchmark (17 K/mW) is the only fit in the lumped model |
| C, τ = C/G | **not identified** by any measurement. Bracketed physically (film-limited ~20 ns … window-limited ~15 ms) and narrowed with the radial model |
| η (radial model scale) | **fitted** to the same CW benchmark. Absorbs the unknown laser-to-specimen transmission |
| Graphene G | **not calibrated**. Scaled from MoSe₂ by the ratio of sheet conductances (literature range) |
| Temperatures in the movies | **predictions**. No temperature is read from image contrast |
