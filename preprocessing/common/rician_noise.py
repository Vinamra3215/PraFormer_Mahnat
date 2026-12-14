"""
Synthetic Rician noise generation used to build every 1-NSA -> 8-NSA dataset
(M4Raw T1, M4Raw T2, fastMRI knee).

The functions below are copied unchanged from the dataset builders
(m4raw/1-8_buildpairs_corrected_single.py, m4raw/1-8_buildpairs_T2_corrected_single.py,
m4raw/regenerate_val_test.py, knee/1-8_buildpairs_corrected_single_knee.py), so the
datasets on disk can be reproduced with this module. `make_nsa_pairs` is the
per-slice loop body of `process_patient_train` in those builders.

Noise model (Gudbjartsson & Patz, MRM 1995):
    magnitude = sqrt((A + n1)^2 + n2^2),   n1, n2 ~ N(0, sigma^2) i.i.d.
Noise level: in air (A ~ 0) the magnitude is Rayleigh distributed with
    E[m] = sigma * sqrt(pi/2)  =>  sigma = mean(background) / sqrt(pi/2),
where "background" = pixels at or below the 10th intensity percentile of the slice.

Note: the knee builder uses 1e-8 instead of 1e-6 as the "no background" /
"skip slice" thresholds; pass `eps=1e-8` to reproduce it exactly.
"""
import numpy as np

NUM_REALIZATIONS = 8   # number of synthetic 1-NSA acquisitions averaged into the 8-NSA target
BACKGROUND_PERCENTILE = 10


def estimate_sigma_from_background(image_slice, background_percentile=BACKGROUND_PERCENTILE, eps=1e-6):
    """Gaussian noise sigma of one magnitude slice from its Rayleigh-distributed background."""
    threshold = np.percentile(image_slice, background_percentile)
    background_pixels = image_slice[image_slice <= threshold]
    if len(background_pixels) == 0 or np.mean(background_pixels) < eps:
        # Fallback when there is no usable background (e.g. zero-filled air)
        return np.std(image_slice) * 0.1
    return np.mean(background_pixels) / np.sqrt(np.pi / 2.0)


def rician_forward_model(clean_slice, sigma):
    """One synthetic 1-NSA magnitude image: sqrt((A + n1)^2 + n2^2)."""
    h, w = clean_slice.shape
    n1 = np.random.normal(0, sigma, (h, w))
    n2 = np.random.normal(0, sigma, (h, w))
    magnitude = np.sqrt((clean_slice + n1) ** 2 + n2 ** 2)
    return magnitude.astype(np.float32)


def make_nsa_pairs(clean_slice, repetition_slices, num_realizations=NUM_REALIZATIONS, eps=1e-6):
    """
    Build the (input, target) pairs for one slice exactly as the builders do.

    clean_slice       : (H, W) clean reference = mean of the real repetitions' RSS magnitudes
    repetition_slices : list of (H, W) single-acquisition RSS slices (sigma is estimated
                        on each and averaged)
    Returns a list of `num_realizations` tuples (input_k, target), where
    target = mean of all realizations (so each input is one of the 8 averaged images),
    or [] if the slice has no estimable noise.
    """
    sigma = np.mean([estimate_sigma_from_background(s, eps=eps) for s in repetition_slices])
    if sigma < eps:
        return []
    realizations = [rician_forward_model(clean_slice, sigma) for _ in range(num_realizations)]
    target = np.mean(realizations, axis=0)
    return [(realizations[k], target) for k in range(num_realizations)]
