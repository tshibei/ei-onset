# Methodology

This document describes the signal-processing pipeline implemented in
`ei-onset`, following Bartolomei, Chauvel, and Wendling (2008).

## Overview

Three stages, applied independently to each channel:

1. **Energy ratio (ER).** Ratio of fast-band to slow-band power in sliding windows.
2. **Page-Hinkley CUSUM change-point detection.** Detect the time at which ER
   undergoes a sustained increase.
3. **Epileptogenicity Index (EI).** Combine discharge magnitude with latency
   relative to the earliest-involved channel.

## Energy ratio

For each window of length `window_sec`:

$$
\mathrm{ER}(t) = \frac{E_{\text{fast}}(t)}{E_{\text{slow}}(t)}
$$

where `fast_band = (12.4, 97.0)` Hz (beta + gamma) and
`slow_band = (3.5, 12.4)` Hz (theta + alpha) by default. Power is estimated
via Welch's method.

## Page-Hinkley CUSUM

For each ER sample, maintain a running mean and cumulative deviation:

$$
U_t = U_{t-1} + (\mathrm{ER}_t - \bar{\mathrm{ER}}_t - \nu)
$$

with bias `ν`. An alarm fires when `U_t - min(U) > λ`. The detected onset
time is the argmin of `U` preceding the alarm — i.e., where the regime change
began.

## Epileptogenicity Index

(To be expanded.) Combines per-channel detection value with relative latency
to derive a single epileptogenicity score per channel, normalised across the
recording.

## References

- Bartolomei F, Chauvel P, Wendling F (2008). "Epileptogenicity of brain
  structures in human temporal lobe epilepsy: a quantified study from
  intracerebral EEG." *Brain* 131(7):1818-1830.
