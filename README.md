# lighthouse-sorter

Amplitude-only spike sorter for "lighthouse" units: units whose spike amplitudes on a given electrode are fully separable from every other waveform on that electrode (typically the unit that dominates the electrode with the largest spike).

Input: Litke raw `.bin` recordings (read via [litkeio](https://pypi.org/project/litkeio/)) or a generic concatenated `.bin` of shape `(n_samples, n_electrodes)`, plus an electrode map.

Output (Kilosort-style): `spike_times.npy`, `spike_clusters.npy`, `spike_amplitudes.npy`, `cluster_KSLabel.tsv`.

Status: pre-0.1.0 scaffold. Core code copied verbatim from Defocus-Analysis and not yet runnable standalone.
