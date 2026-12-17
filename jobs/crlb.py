import sys, json
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
sys.path.insert(0, "/scratch/ypz5502/hackathon_1.20")
import In2Se3_unet as M
D = "/scratch/ypz5502/hackathon_1.20/datasets_In2Se3/N1000_clean10_low0_high90"
images, meta, pts = M.load_dataset(D); px = M.pixel_A_of(D)
te = json.load(open("/scratch/ypz5502/hackathon_1.20/In2Se3_runs/models/N1000_clean10_low0_high90/seed1/split.json"))["test"]
rows = {}
for i in te:
    im = images[i]
    noise = (im - gaussian_filter(im, 1.5)).std() * 1.0     # residual after smoothing: ~ noise std (slightly underestimated)
    # noise correction for the smoothing kernel (white noise): residual var = sigma^2 (1 - 2*k0 + sum k^2), approx 0.88 for sigma=1.5
    noise /= np.sqrt(0.88)
    sm = gaussian_filter(im, 1.5)
    bg = np.percentile(sm, 10)
    amp = []
    for x, y, s, l in pts[i]:
        xi, yi = int(round(x)), int(round(y))
        if 3 <= xi < 253 and 3 <= yi < 253:
            amp.append(sm[yi, xi] - bg)
    amp = np.array(amp)
    lv = M.level_of(meta[i])
    # per-pixel amplitude of the *unsmoothed* blob is higher than the smoothed one; use smoothed peak as a conservative A
    rows.setdefault(lv, []).append((noise, np.median(amp), np.percentile(amp, 10)))
print("level   noise sigma   median column amp (smoothed)   A/sigma    1-column CRLB (pm), median / weakest-10% columns   measured std (pm) [baseline seed1]")
meas = {"clean": 0.8, "N100": 1.5, "N316": 1.15, "N1000": 0.9}
for lv in ("clean", "N100", "N316", "N1000"):
    a = np.array(rows[lv])
    snr_med = a[:, 1] / a[:, 0]; snr_weak = a[:, 2] / a[:, 0]
    crlb = lambda s: np.sqrt(2 / np.pi) / s * px * 1000   # pm
    print(f"{lv:<6} {np.median(a[:,0]):10.4f} {np.median(a[:,1]):22.3f} {np.median(snr_med):12.1f} {np.median(crlb(snr_med)):12.1f} / {np.median(crlb(snr_weak)):.1f}  {meas[lv]:>26}")
