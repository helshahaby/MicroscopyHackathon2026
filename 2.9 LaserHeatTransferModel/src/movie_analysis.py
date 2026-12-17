"""Analysis of the two published TEM movies (OpenCV + NumPy).

What is measured (direct observations):
  * the 9.2 mW frames, via the supplied frame-to-power map;
  * the pixel size, from the scale bar burned into each movie (bar length measured in
    pixels; the bar's nm value is read from its burned-in label — the metadata column
    ``image_scale_nm_per_pixel`` is empty);
  * a lattice-fringe energy map (band-pass 0.25–1.0 nm periods) used to place an
    objective region of interest;
  * the dominant fringe spacing inside that ROI from its power spectrum;
  * a frame-by-frame fringe-energy index versus laser power.

What is NOT done: no temperature is inferred from brightness, contrast or crystallinity.
Fringe energy also depends on defocus, drift and thickness, so it is an image-contrast
proxy for local order, not a thermometer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import data_io

# Values printed on the burned-in scale bars (read visually from the movie frames).
SCALE_BAR_LABEL_NM = {"S1": 5.0, "S2": 10.0}
SUBSTRATE = {"S1": "graphene", "S2": "MoSe2"}
BAND_NM = (0.25, 1.0)          # fringe periods counted as lattice/layer order


@dataclass
class MovieData:
    movie_id: str
    frames: np.ndarray          # (n, H, W) uint8 grayscale
    fps: float


def read_movie(movie_id: str) -> MovieData:
    path = data_io.ensure_movies()[movie_id]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"OpenCV could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return MovieData(movie_id, np.array(frames), fps)


def measure_scale_bar(frame: np.ndarray) -> dict:
    """Length (px) of the white scale bar in the lower-left corner of a frame."""
    H, W = frame.shape
    y0, x1 = int(0.88 * H), int(0.5 * W)
    region = frame[y0:, :x1] >= 235
    best = (0, 0, 0, 0)
    for j, row in enumerate(region):
        padded = np.concatenate([[0], row.astype(int), [0]])
        d = np.diff(padded)
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(starts):
            k = int(np.argmax(ends - starts))
            if ends[k] - starts[k] > best[0]:
                best = (int(ends[k] - starts[k]), y0 + j, int(starts[k]), int(ends[k]))
    return {"length_px": best[0], "row": best[1], "x_start": best[2], "x_end": best[3]}


def pixel_size_nm(md: MovieData, frame_index: int) -> dict:
    bar = measure_scale_bar(md.frames[frame_index])
    if bar["length_px"] < 50:
        raise RuntimeError("scale bar not found")
    return {**bar, "bar_nm": SCALE_BAR_LABEL_NM[md.movie_id],
            "nm_per_px": SCALE_BAR_LABEL_NM[md.movie_id] / bar["length_px"]}


def _overlay_mask(shape) -> np.ndarray:
    """True where burned-in overlays (power label top-right, scale bar bottom-left) sit."""
    H, W = shape
    m = np.zeros(shape, bool)
    m[: int(0.12 * H), int(0.62 * W):] = True
    m[int(0.85 * H):, : int(0.42 * W)] = True
    return m


def bandpass_energy(img: np.ndarray, nm_per_px: float, band_nm=BAND_NM, smooth_nm=0.8) -> np.ndarray:
    """Local energy of fringes with periods inside ``band_nm`` (FFT band-pass, squared, blurred)."""
    f = img.astype(float)
    f = (f - f.mean()) / (f.std() + 1e-9)
    H, W = f.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    fr = np.sqrt(fx ** 2 + fy ** 2)                          # cycles / px
    lo, hi = nm_per_px / band_nm[1], nm_per_px / band_nm[0]  # cycles / px
    mask = ((fr >= lo) & (fr <= hi)).astype(float)
    bp = np.real(np.fft.ifft2(np.fft.fft2(f) * mask))
    sigma = smooth_nm / nm_per_px
    return cv2.GaussianBlur(bp ** 2, (0, 0), sigma)


def _bandpass(img: np.ndarray, nm_per_px: float, band_nm=BAND_NM) -> np.ndarray:
    f = img.astype(float)
    f = (f - f.mean()) / (f.std() + 1e-9)
    H, W = f.shape
    fr = np.hypot(np.fft.fftfreq(W)[None, :], np.fft.fftfreq(H)[:, None])
    mask = ((fr >= nm_per_px / band_nm[1]) & (fr <= nm_per_px / band_nm[0])).astype(float)
    return np.real(np.fft.ifft2(np.fft.fft2(f) * mask))


def fringe_coherence(img: np.ndarray, nm_per_px: float, window_nm=0.6) -> np.ndarray:
    """Orientational coherence (0..1) of the band-passed image from the structure tensor.

    Lattice fringes are locally oriented (coherence -> 1); amorphous phase-contrast
    speckle has the same spatial frequencies but is isotropic (coherence ~0.2).
    """
    b = _bandpass(img, nm_per_px)
    gx = cv2.Sobel(b, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_64F, 0, 1, ksize=3)
    s = window_nm / nm_per_px
    J11 = cv2.GaussianBlur(gx * gx, (0, 0), s)
    J22 = cv2.GaussianBlur(gy * gy, (0, 0), s)
    J12 = cv2.GaussianBlur(gx * gy, (0, 0), s)
    return np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2) / (J11 + J22 + 1e-12)


def particle_mask(img: np.ndarray, nm_per_px: float, z=2.5, grow_nm=1.5) -> np.ndarray:
    """Dark, compact particles (and their Fresnel fringes) to exclude from ROI search."""
    sm = cv2.GaussianBlur(img.astype(float), (0, 0), 0.4 / nm_per_px)
    dark = sm < sm.mean() - z * sm.std()
    k = max(3, int(2 * grow_nm / nm_per_px) | 1)
    return cv2.dilate(dark.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def global_fringe_index(md: MovieData, nm_per_px: float) -> np.ndarray:
    """Mean fringe coherence per frame (overlays excluded). Diagnostic only."""
    keep = ~_overlay_mask(md.frames.shape[1:])
    return np.array([fringe_coherence(fr, nm_per_px)[keep].mean() for fr in md.frames])


def select_roi(order: np.ndarray, box_px: int, exclude: np.ndarray | None = None) -> tuple[int, int, int, int]:
    """Square window (x, y, w, h) with the highest mean order score, avoiding overlays,
    excluded pixels (particles) and the frame edges."""
    H, W = order.shape
    mean = cv2.boxFilter(order, -1, (box_px, box_px), normalize=True, borderType=cv2.BORDER_CONSTANT)
    bad0 = _overlay_mask(order.shape)
    if exclude is not None:
        bad0 |= exclude
    bad = cv2.dilate(bad0.astype(np.uint8), np.ones((box_px, box_px), np.uint8)) > 0
    half = box_px // 2
    bad[:half + 4, :] = bad[-half - 4:, :] = True
    bad[:, :half + 4] = bad[:, -half - 4:] = True
    mean[bad] = -np.inf
    cy, cx = np.unravel_index(np.argmax(mean), mean.shape)
    return int(cx - half), int(cy - half), box_px, box_px


def roi_spectrum(patch: np.ndarray, nm_per_px: float, band_nm=BAND_NM) -> dict:
    """Radially averaged power spectrum of a Hann-windowed patch; dominant period in band."""
    p = patch.astype(float)
    p = (p - p.mean()) * np.outer(np.hanning(p.shape[0]), np.hanning(p.shape[1]))
    n = 4 * max(p.shape)                                    # zero-pad for finer sampling
    F = np.fft.fftshift(np.abs(np.fft.fft2(p, s=(n, n))) ** 2)
    c = n // 2
    yy, xx = np.indices(F.shape)
    rr = np.hypot(xx - c, yy - c)
    rbin = rr.astype(int)
    prof = np.bincount(rbin.ravel(), F.ravel()) / np.maximum(np.bincount(rbin.ravel()), 1)
    k = np.arange(len(prof))
    with np.errstate(divide="ignore"):
        period_nm = np.where(k > 0, n * nm_per_px / np.maximum(k, 1), np.inf)
    inband = (period_nm >= band_nm[0]) & (period_nm <= band_nm[1])
    # remove smooth 1/f background with a power-law fit in band, then take the peak
    kk, pp = k[inband], prof[inband]
    coef = np.polyfit(np.log(kk), np.log(pp), 1)
    excess = pp / np.exp(np.polyval(coef, np.log(kk)))
    i = int(np.argmax(excess))
    return {"dominant_period_nm": float(period_nm[inband][i]), "peak_excess_over_background": float(excess[i]),
            "spectrum": F, "profile_period_nm": period_nm[inband], "profile_excess": excess}


def analyse_movie(movie_id: str, power_mW: float, roi_fov_fraction: float = 0.2) -> dict:
    """Full analysis of one movie at one power level.

    ROI rule (objective, identical for both movies): square of side FOV/5 that maximises
    the *gain* in fringe coherence between the 0 mW baseline frame (registered by phase
    correlation) and the representative 9.2 mW frame, excluding overlays and dark particles.
    """
    md = read_movie(movie_id)
    frames_92 = data_io.frames_at_power(movie_id, power_mW)
    frames_0 = data_io.frames_at_power(movie_id, 0.0)
    cal = pixel_size_nm(md, frames_92[0])
    nmpp = cal["nm_per_px"]
    idx = global_fringe_index(md, nmpp)
    rep = max(frames_92, key=lambda i: idx[i])          # most coherent frame of the block
    base = frames_0[0]
    img, img0 = md.frames[rep], md.frames[base]
    order = fringe_coherence(img, nmpp)
    order0 = fringe_coherence(img0, nmpp)
    (dx, dy), resp = cv2.phaseCorrelate(np.float32(img0), np.float32(img))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    order0_reg = cv2.warpAffine(order0, M, order0.shape[::-1])
    img0_reg = cv2.warpAffine(img0, M, img0.shape[::-1], borderMode=cv2.BORDER_REFLECT)
    box = int(round(roi_fov_fraction * img.shape[1]))
    roi = select_roi(order - order0_reg, box, exclude=particle_mask(img, nmpp))
    x, y, w, h = roi
    spec_92 = roi_spectrum(img[y:y + h, x:x + w], nmpp)
    spec_0 = roi_spectrum(img0_reg[y:y + h, x:x + w], nmpp)
    fm = data_io.load_frame_map()
    fm = fm[fm.movie_id == movie_id].sort_values("frame_index_0_based")
    return {
        "movie_id": movie_id, "substrate": SUBSTRATE[movie_id], "n_frames": len(md.frames), "fps": md.fps,
        "frame_size_px": tuple(int(v) for v in md.frames.shape[1:]), "frames_at_power": frames_92,
        "baseline_frames": frames_0, "representative_frame": int(rep), "baseline_frame": int(base),
        "playback_time_s": float(fm.loc[fm.frame_index_0_based == rep, "playback_time_s"].iloc[0]),
        "calibration": cal, "field_of_view_nm": md.frames.shape[2] * nmpp,
        "roi_px": roi, "roi_nm": tuple(v * nmpp for v in roi),
        "roi_coherence_9p2mW": float(order[y:y + h, x:x + w].mean()),
        "roi_coherence_0mW_registered": float(order0_reg[y:y + h, x:x + w].mean()),
        "frame_coherence_whole_field_0mW": float(idx[base]),
        "frame_coherence_9p2mW_block": {int(i): float(idx[i]) for i in frames_92},
        "roi_dominant_period_nm_9p2mW": spec_92["dominant_period_nm"],
        "roi_peak_excess_9p2mW": spec_92["peak_excess_over_background"],
        "roi_dominant_period_nm_0mW": spec_0["dominant_period_nm"],
        "roi_peak_excess_0mW": spec_0["peak_excess_over_background"],
        "registration_shift_px": (float(dx), float(dy)), "registration_response": float(resp),
        "fringe_index": idx, "power_by_frame": fm.power_label_mW.to_numpy(float),
        "_img": img, "_img0_reg": img0_reg, "_order": order, "_order0_reg": order0_reg,
        "_spec_92": spec_92, "_spec_0": spec_0,
    }


def annotate_frame(res: dict, out_path, title: str):
    """Publication figure: registered 0 mW frame, annotated 9.2 mW frame, ROI zooms and ROI spectrum."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    nmpp = res["calibration"]["nm_per_px"]
    x, y, w, h = res["roi_px"]
    img, img0 = res["_img"], res["_img0_reg"]
    fig = plt.figure(figsize=(12.5, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, width_ratios=[1.35, 1.35, 1, 1], height_ratios=[1, 1, 0.09])
    axes = [fig.add_subplot(gs[:2, 0]), fig.add_subplot(gs[:2, 1]), fig.add_subplot(gs[0, 2]),
            fig.add_subplot(gs[0, 3]), fig.add_subplot(gs[1, 2:])]
    note_ax = fig.add_subplot(gs[2, :])
    note_ax.set_axis_off()

    def scalebar(ax, length_nm, img_w_px, img_h_px, color="white"):
        L = length_nm / nmpp
        x0, y0 = img_w_px - L - 0.05 * img_w_px, img_h_px - 0.05 * img_h_px
        ax.plot([x0, x0 + L], [y0, y0], color=color, lw=4, solid_capstyle="butt")
        ax.text(x0 + L / 2, y0 - 0.025 * img_h_px, f"{length_nm:g} nm", color=color, ha="center", va="bottom",
                fontsize=10, fontweight="bold")

    for ax, im, lab in ((axes[0], img0, f"frame {res['baseline_frame']} · 0 mW (registered)"),
                        (axes[1], img, f"frame {res['representative_frame']} · 9.2 mW")):
        ax.imshow(im, cmap="gray")
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#f47230", lw=2))
        if y > 40:
            ax.text(x, y - 6, "ROI", color="#f47230", fontsize=11, fontweight="bold", va="bottom")
        else:
            ax.text(x, y + h + 6, "ROI", color="#f47230", fontsize=11, fontweight="bold", va="top")
        scalebar(ax, 5.0, im.shape[1], im.shape[0])
        ax.set_title(lab, fontsize=11, color="#191919")
        ax.set_axis_off()
    for ax, im, lab, coh in ((axes[2], img0, "ROI · 0 mW", res["roi_coherence_0mW_registered"]),
                             (axes[3], img, "ROI · 9.2 mW", res["roi_coherence_9p2mW"])):
        ax.imshow(im[y:y + h, x:x + w], cmap="gray")
        scalebar(ax, 1.0, w, h)
        ax.set_title(f"{lab}\nfringe coherence {coh:.2f}", fontsize=10, color="#191919")
        ax.set_axis_off()
    ax = axes[4]
    for spec, col, lab in ((res["_spec_0"], "#8c8c8c", "0 mW"), (res["_spec_92"], "#257de0", "9.2 mW")):
        ax.plot(spec["profile_period_nm"], spec["profile_excess"], color=col, lw=2, label=lab)
    ax.axvline(res["roi_dominant_period_nm_9p2mW"], color="#257de0", ls=":", lw=1.5)
    ax.text(res["roi_dominant_period_nm_9p2mW"], ax.get_ylim()[1] * 0.95,
            f" {res['roi_dominant_period_nm_9p2mW']:.2f} nm", color="#191919", va="top", fontsize=10)
    ax.set_xlabel("Fringe period in ROI (nm)")
    ax.set_ylabel("Power / background fit")
    ax.set_title("ROI power spectrum (radially averaged)", fontsize=10)
    ax.legend(frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.suptitle(title, fontsize=13, color="#191919")
    note_ax.text(0.0, 0.5, f"Scale from burned-in {res['calibration']['bar_nm']:g} nm bar = "
             f"{res['calibration']['length_px']} px  ->  {nmpp * 1000:.1f} pm/px.  ROI chosen automatically "
             "(max fringe-coherence gain vs registered 0 mW frame). Image contrast is not a thermometer.",
             fontsize=8.5, color="#666666", transform=note_ax.transAxes, va="center")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
