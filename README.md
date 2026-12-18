# MicroscopyHackathon2026

Solutions, pipelines, and technical write-ups for **5 challenges** from the **Microscopy Hackathon 2026**, spanning image restoration, correlative microscopy movie analysis, electronic cascade modeling, laser heat transfer simulation, and carbon nanotube (CNT) characterization.

---

## Repository Structure

```text
MicroscopyHackathon2026/
├── 1.2 Inpainting_ScanPrediction/        # Scan inpainting & predictive reconstruction
├── 1.22 CorrelativeMicroscopy/           # Correlative microscopy movie analysis & write-up
├── 2.3 ElectronicCascade/                # Electronic cascade modeling pipeline
├── 2.9 LaserHeatTransferModel/           # Laser-induced heat transfer simulation
├── 3.6 CarbonNanoTubeCharacterization/   # CNT segmentation & structural characterization
└── README.md
```

---

## Challenges Overview

### 1.2 — Inpainting & Scan Prediction
**Directory:** [`1.2 Inpainting_ScanPrediction/`](./1.2%20Inpainting_ScanPrediction)

Reconstructs missing, sparse, or corrupted scan regions and predicts unmeasured areas to accelerate microscopy acquisition while preserving structural fidelity.

* **Core tasks:** Masked/sparse scan inpainting, predictive reconstruction, and quantitative quality evaluation (e.g., PSNR / SSIM / MAE).
* **Status:** Latest project files synced and uploaded.

---

### 1.22 — Correlative Microscopy
**Directory:** [`1.22 CorrelativeMicroscopy/`](./1.22%20CorrelativeMicroscopy)

Analyzes and correlates multi-modal / time-resolved microscopy data, including frame-to-frame movie analysis and cross-modal feature alignment.

* **Core tasks:** Correlative registration, temporal/movie analysis, and technical documentation.
* **Key artifact:** Updated technical write-up PDF inside the challenge folder.

---

### 2.3 — Electronic Cascade
**Directory:** [`2.3 ElectronicCascade/`](./2.3%20ElectronicCascade)

Modeling and analysis pipeline for electronic cascade phenomena, maintained in a clean repository state without virtual environments or oversized binary artifacts.

* **Core tasks:** Physics/ML modeling, data processing, and evaluation.
* **Note:** `.venv` and artifacts larger than 100 MB are intentionally excluded via `.gitignore`. Download or regenerate large datasets/checkpoints locally before running.

---

### 2.9 — Laser Heat Transfer Model
**Directory:** [`2.9 LaserHeatTransferModel/`](./2.9%20LaserHeatTransferModel)

Simulates and analyzes laser-induced thermal transport and heat transfer dynamics across microscopy samples.

* **Core tasks:** Thermal modeling, parameter sweeps, and temperature-profile visualization.

---

### 3.6 — Carbon Nanotube Characterization
**Directory:** [`3.6 CarbonNanoTubeCharacterization/`](./3.6%20CarbonNanoTubeCharacterization)

Extracts morphological and structural descriptors from carbon nanotube (CNT) microscopy imagery.

* **Core tasks:** Preprocessing, feature/tube detection, and quantitative characterization metrics.

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/helshahaby/MicroscopyHackathon2026.git
cd MicroscopyHackathon2026
```

### 2. Set up a Python environment
Each challenge folder can be run independently using a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell/CMD)
```

Install dependencies inside the specific challenge directory (if a `requirements.txt` or `pyproject.toml` is present):

```bash
cd "1.2 Inpainting_ScanPrediction"
pip install -r requirements.txt
```

### 3. Large Files & Artifacts
To keep the repository lightweight and GitHub-compliant:
* Local virtual environments (`.venv/`) are excluded.
* Raw datasets, model checkpoints, and generated outputs exceeding **100 MB** are not tracked in Git.

---

## Tech Stack

* **Languages:** Python
* **Scientific / ML / Imaging:** NumPy, SciPy, PyTorch / scikit-learn, OpenCV, Matplotlib *(varies by challenge)*
* **Documentation & Demos:** Jupyter Notebooks, PDF technical write-ups, Streamlit *(where applicable)*

---

## Reproducibility & Notes

* Run scripts from within each challenge's directory so relative paths resolve properly.
* Check individual subdirectories for challenge-specific READMEs, notebooks, or configuration files.

---

## Author

* **Hossam Elshahaby** — [@helshahaby](https://github.com/helshahaby)
