import marimo

__generated_with = "0.23.11"
app = marimo.App(width="full")

with app.setup:
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import visionloader as vl
    from scipy import signal
    from scipy.stats import gaussian_kde
    from litkeio import LitkeReader

    RAW_ROOT = Path("/media/drezeanu/RawData/data/raw")
    LIGHTHOUSE_ROOT = Path("/media/drezeanu/MEA_SSD/lighthouse/data/sorted")
    KILOSORT_ROOT = Path("/media/drezeanu/MEA_SSD/mea_ssd/data/sorted")
    SORT_SUBFOLDER = "kilosort2.5"
    DATASETS = [
        ("20260508C", "data004"),
        ("20260508C", "data007"),
        ("20250514C", "data003"),
        ("20260810C", "data013"),
    ]

    # Fixed series colors: identity follows the entity, never the cutoff count.
    SOURCE_COLORS = {"lighthouse": "#1f77b4", "kilosort": "#ff7f0e"}
    SERIES_COLORS = ["#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]

    # Old Defocus-Analysis method, reproduced with its exact constants.
    OLD_SAMPLE_RATE_HZ = 20_000  # hard-coded in clean_raw_trace
    OLD_CUTOFF_HZ = 300
    OLD_FILTER_ORDER = 2
    OLD_THRESHOLD_K = 3.5
    OLD_PEAK_DISTANCE_SAMPLES = 20
    OLD_GRID_POINTS = 1000
    OLD_VALLEY_PROMINENCE = 0.002
    OLD_BOUNDARY_CUTOFF = 0.3


@app.cell
def _():
    mo.md(r"""
    # Phase 1: exploration

    Settles three choices on real data: high-pass cutoff, density/KDE method,
    and how small a unit's amplitude mode sits next to the noise bulk.
    Old lighthouse units and KS2.5 units are references, not targets.
    """)
    return


@app.cell
def _():
    # Pair: Dragos fills these in. Downstream cells stop until they are set.
    HIGHPASS_CUTOFFS_HZ = None  # list; plan candidates 150 / 300 / 500
    FILTER_ORDER = None  # Butterworth order (single pass)
    THRESHOLD_K = None  # detection threshold in noise sigmas
    DEAD_TIME_MS = None  # minimum spacing between crossings
    KDE_BANDWIDTHS_SIGMA = None  # list of fixed KDE widths in noise-sigma units
    PSD_WINDOW_S = None  # seconds of raw data fed to Welch
    PSD_SEGMENT_S = None  # Welch segment length in seconds
    TRACE_WINDOW_S = None  # width of the trace view
    REFERENCE_ALIGN_MS = None  # +/- window around a reference spike time
    return (
        DEAD_TIME_MS,
        FILTER_ORDER,
        HIGHPASS_CUTOFFS_HZ,
        KDE_BANDWIDTHS_SIGMA,
        PSD_SEGMENT_S,
        PSD_WINDOW_S,
        REFERENCE_ALIGN_MS,
        THRESHOLD_K,
        TRACE_WINDOW_S,
    )


@app.function
def load_reference_units(sort_folder):
    """Spike times and dominant electrode (EI trough) for every unit."""
    datafile_stem = next(Path(sort_folder).glob("*.neurons")).stem
    neurons = vl.NeuronsReader(str(sort_folder), datafile_stem)
    spike_times_by_unit = neurons.get_spike_sample_nums_for_all_real_neurons()
    ei_reader = vl.EIReader(str(sort_folder), datafile_stem)
    units = []
    missing_ei_ids = []
    for unit_id, spike_times in spike_times_by_unit.items():
        if unit_id not in ei_reader.cell_id_to_offset:
            missing_ei_ids.append(unit_id)
            continue
        ei = ei_reader.get_ei_for_cell_id(unit_id).ei  # row i = electrode i + 1
        trough_electrode = int(np.argmin(ei.min(axis=1))) + 1
        units.append(
            {
                "unit_id": int(unit_id),
                "electrode": trough_electrode,
                "spike_times": np.sort(np.asarray(spike_times, dtype=np.int64)),
            }
        )
    return units, missing_ei_ids, neurons.n_samples


@app.function
def highpass(raw_trace, sample_rate, cutoff_hz, filter_order):
    """Mean-subtract in float, then zero-phase Butterworth high-pass."""
    sos = signal.butter(
        filter_order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos"
    )
    centered = raw_trace.astype(np.float32) - np.float32(raw_trace.mean())
    return signal.sosfiltfilt(sos, centered).astype(np.float32)


@app.function
def detect_crossings(filtered_trace, threshold_k, dead_time_samples):
    """Negative peaks below -k * MAD sigma; amplitudes returned positive."""
    noise_sigma = np.median(np.abs(filtered_trace)) / 0.6745
    crossing_times, _ = signal.find_peaks(
        -filtered_trace,
        height=threshold_k * noise_sigma,
        distance=max(1, dead_time_samples),
    )
    return crossing_times, -filtered_trace[crossing_times], noise_sigma


@app.function
def reference_amplitudes(filtered_trace, spike_times, align_samples):
    """Most negative filtered sample within +/- align window of each spike."""
    in_bounds = (spike_times >= align_samples) & (
        spike_times < len(filtered_trace) - align_samples
    )
    offsets = np.arange(-align_samples, align_samples + 1)
    windows = spike_times[in_bounds][:, None] + offsets[None, :]
    return -filtered_trace[windows].min(axis=1)


@app.function
def fraction_matched(crossing_times, reference_times, tolerance_samples):
    """Fraction of crossings within tolerance of any reference spike."""
    if len(crossing_times) == 0 or len(reference_times) == 0:
        return np.nan
    insert_index = np.searchsorted(reference_times, crossing_times)
    left = reference_times[np.clip(insert_index - 1, 0, len(reference_times) - 1)]
    right = reference_times[np.clip(insert_index, 0, len(reference_times) - 1)]
    nearest = np.minimum(np.abs(crossing_times - left), np.abs(right - crossing_times))
    return float(np.mean(nearest <= tolerance_samples))


@app.function
def units_on_electrode(units, electrode):
    return [unit for unit in units if unit["electrode"] == electrode]


@app.function
def merged_spike_times(units):
    if not units:
        return np.array([], dtype=np.int64)
    return np.sort(np.concatenate([unit["spike_times"] for unit in units]))


@app.cell
def _():
    dataset_dropdown = mo.ui.dropdown(
        options={f"{experiment} {datafile}": (experiment, datafile)
                 for experiment, datafile in DATASETS},
        value=f"{DATASETS[0][0]} {DATASETS[0][1]}",
        label="Dataset",
    )
    dataset_dropdown
    return (dataset_dropdown,)


@app.cell
def _(dataset_dropdown):
    experiment, datafile = dataset_dropdown.value
    raw_folder = RAW_ROOT / experiment / datafile
    with LitkeReader(str(raw_folder)) as _reader:
        n_samples = _reader.length
        sample_rate = float(_reader.header.sample_rate)
        array_id = _reader.array_id
        num_electrodes = _reader.num_electrodes
    mo.md(
        f"**{experiment} {datafile}**: {n_samples:,} samples, "
        f"{sample_rate:g} Hz ({n_samples / sample_rate / 60:.1f} min), "
        f"array {array_id}, {num_electrodes} electrodes"
    )
    return datafile, experiment, n_samples, num_electrodes, raw_folder, sample_rate


@app.cell
def _(datafile, experiment, n_samples):
    lighthouse_units, _lh_missing, _lh_n_samples = load_reference_units(
        LIGHTHOUSE_ROOT / experiment / datafile / SORT_SUBFOLDER
    )
    kilosort_units, _ks_missing, _ks_n_samples = load_reference_units(
        KILOSORT_ROOT / experiment / datafile / SORT_SUBFOLDER
    )
    mo.md(
        f"Lighthouse: {len(lighthouse_units)} units "
        f"({len(_lh_missing)} without EI), .neurons n_samples {_lh_n_samples:,}  \n"
        f"Kilosort: {len(kilosort_units)} units "
        f"({len(_ks_missing)} without EI), .neurons n_samples {_ks_n_samples:,}  \n"
        f"Raw n_samples {n_samples:,}"
    )
    return kilosort_units, lighthouse_units


@app.cell
def _(kilosort_units, lighthouse_units, num_electrodes):
    _category_order = ["both", "kilosort only", "lighthouse only", "neither"]
    _rows = []
    for _electrode in range(1, num_electrodes + 1):
        _lh_here = units_on_electrode(lighthouse_units, _electrode)
        _ks_here = units_on_electrode(kilosort_units, _electrode)
        if _lh_here and _ks_here:
            _category = "both"
        elif _ks_here:
            _category = "kilosort only"
        elif _lh_here:
            _category = "lighthouse only"
        else:
            _category = "neither"
        _rows.append(
            {
                "electrode": _electrode,
                "category": _category,
                "lighthouse units": len(_lh_here),
                "lighthouse spikes": sum(len(u["spike_times"]) for u in _lh_here),
                "kilosort units": len(_ks_here),
                "kilosort spikes": sum(len(u["spike_times"]) for u in _ks_here),
            }
        )
    _rows.sort(key=lambda row: (_category_order.index(row["category"]),
                                row["electrode"]))
    electrode_table = mo.ui.table(_rows, selection="multi", page_size=20)
    electrode_table
    return (electrode_table,)


@app.cell
def _():
    load_button = mo.ui.run_button(
        label="Load selected electrodes (whole datafile; can take minutes)"
    )
    load_button
    return (load_button,)


@app.cell
def _(electrode_table, load_button, n_samples, raw_folder):
    mo.stop(not load_button.value, mo.md("Select 3-4 electrodes, then load."))
    selected_electrodes = sorted(row["electrode"] for row in electrode_table.value)
    mo.stop(not selected_electrodes, mo.md("No electrodes selected."))
    # Channel 0 is TTL, so electrode e is channel e; columns come back sorted.
    with LitkeReader(str(raw_folder)) as _reader:
        _block = _reader.get_data(0, n_samples, channels=selected_electrodes)
    raw_traces = {
        electrode: np.ascontiguousarray(_block[:, column])
        for column, electrode in enumerate(selected_electrodes)
    }
    del _block
    return raw_traces, selected_electrodes


@app.cell
def _(n_samples, sample_rate, selected_electrodes):
    focus_dropdown = mo.ui.dropdown(
        options={str(electrode): electrode for electrode in selected_electrodes},
        value=str(selected_electrodes[0]),
        label="Focus electrode",
    )
    trace_start = mo.ui.number(
        start=0, stop=n_samples / sample_rate, step=0.1, value=0,
        label="Trace start (s)",
    )
    mo.hstack([focus_dropdown, trace_start], justify="start")
    return focus_dropdown, trace_start


@app.cell
def _(
    DEAD_TIME_MS,
    FILTER_ORDER,
    HIGHPASS_CUTOFFS_HZ,
    THRESHOLD_K,
    focus_dropdown,
    kilosort_units,
    lighthouse_units,
    raw_traces,
    sample_rate,
):
    mo.stop(
        None in (HIGHPASS_CUTOFFS_HZ, FILTER_ORDER, THRESHOLD_K, DEAD_TIME_MS),
        mo.md("Set HIGHPASS_CUTOFFS_HZ, FILTER_ORDER, THRESHOLD_K, DEAD_TIME_MS."),
    )
    focus_electrode = focus_dropdown.value
    focus_lighthouse_units = units_on_electrode(lighthouse_units, focus_electrode)
    focus_kilosort_units = units_on_electrode(kilosort_units, focus_electrode)
    _dead_time_samples = round(DEAD_TIME_MS * sample_rate / 1000)
    filtered_by_cutoff = {}
    detections_by_cutoff = {}
    for _cutoff in HIGHPASS_CUTOFFS_HZ:
        _filtered = highpass(
            raw_traces[focus_electrode], sample_rate, _cutoff, FILTER_ORDER
        )
        filtered_by_cutoff[_cutoff] = _filtered
        detections_by_cutoff[_cutoff] = detect_crossings(
            _filtered, THRESHOLD_K, _dead_time_samples
        )
    return (
        detections_by_cutoff,
        filtered_by_cutoff,
        focus_electrode,
        focus_kilosort_units,
        focus_lighthouse_units,
    )


@app.cell
def _(
    TRACE_WINDOW_S,
    THRESHOLD_K,
    detections_by_cutoff,
    filtered_by_cutoff,
    focus_electrode,
    focus_kilosort_units,
    focus_lighthouse_units,
    raw_traces,
    sample_rate,
    trace_start,
):
    mo.stop(TRACE_WINDOW_S is None, mo.md("Set TRACE_WINDOW_S."))
    _first = int(trace_start.value * sample_rate)
    _last = _first + int(TRACE_WINDOW_S * sample_rate)
    _time_s = np.arange(_first, _last) / sample_rate
    _raw = raw_traces[focus_electrode][_first:_last].astype(np.float32)
    _references = {
        "lighthouse": merged_spike_times(focus_lighthouse_units),
        "kilosort": merged_spike_times(focus_kilosort_units),
    }
    _fig, _axes = plt.subplots(
        1 + len(filtered_by_cutoff), 1, sharex=True,
        figsize=(14, 2.2 * (1 + len(filtered_by_cutoff))),
    )
    _axes[0].plot(_time_s, _raw - _raw.mean(), color="0.3", linewidth=0.6)
    _axes[0].set_ylabel("raw (ADC)")
    for _index, (_cutoff, _filtered) in enumerate(filtered_by_cutoff.items()):
        _ax = _axes[_index + 1]
        _ax.plot(_time_s, _filtered[_first:_last],
                 color=SERIES_COLORS[_index], linewidth=0.6)
        _noise_sigma = detections_by_cutoff[_cutoff][2]
        _ax.axhline(-THRESHOLD_K * _noise_sigma, color="0.5", linestyle="--",
                    linewidth=0.8)
        _ax.set_ylabel(f"{_cutoff} Hz")
    # Reference spike ticks along the top of every panel (axes-fraction y).
    for _ax in _axes:
        for (_source, _times), (_low, _high) in zip(
            _references.items(), [(0.9, 1.0), (0.8, 0.9)]
        ):
            _visible = _times[(_times >= _first) & (_times < _last)] / sample_rate
            _ax.vlines(_visible, _low, _high, transform=_ax.get_xaxis_transform(),
                       color=SOURCE_COLORS[_source], linewidth=1.0, label=_source)
    _axes[0].legend(loc="upper right", fontsize=8)
    _axes[-1].set_xlabel("time (s)")
    _fig.suptitle(f"electrode {focus_electrode}")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(
    FILTER_ORDER,
    HIGHPASS_CUTOFFS_HZ,
    PSD_SEGMENT_S,
    PSD_WINDOW_S,
    focus_electrode,
    raw_traces,
    sample_rate,
):
    mo.stop(
        None in (PSD_WINDOW_S, PSD_SEGMENT_S, HIGHPASS_CUTOFFS_HZ, FILTER_ORDER),
        mo.md("Set PSD_WINDOW_S, PSD_SEGMENT_S (and the filter parameters)."),
    )
    _segment = raw_traces[focus_electrode][: int(PSD_WINDOW_S * sample_rate)]
    _segment = _segment.astype(np.float32) - _segment.mean()
    _frequencies, _power = signal.welch(
        _segment, fs=sample_rate, nperseg=int(PSD_SEGMENT_S * sample_rate)
    )
    _fig, (_ax_psd, _ax_response) = plt.subplots(1, 2, figsize=(14, 4))
    _ax_psd.loglog(_frequencies[1:], _power[1:], color="0.3", linewidth=0.8)
    _ax_psd.set_xlabel("frequency (Hz)")
    _ax_psd.set_ylabel("PSD (ADC$^2$/Hz)")
    _ax_psd.set_title(f"raw, electrode {focus_electrode}")
    for _index, _cutoff in enumerate(HIGHPASS_CUTOFFS_HZ):
        _sos = signal.butter(FILTER_ORDER, _cutoff, btype="highpass",
                             fs=sample_rate, output="sos")
        _response_freqs, _response = signal.sosfreqz(
            _sos, worN=4096, fs=sample_rate
        )
        _gain_db = 20 * np.log10(np.maximum(np.abs(_response), 1e-12))
        _ax_response.semilogx(_response_freqs[1:], _gain_db[1:],
                              color=SERIES_COLORS[_index], label=f"{_cutoff} Hz")
        # Pair (Dragos): add the sosfiltfilt effective response here.
    _ax_response.set_ylim(-60, 5)
    _ax_response.set_xlabel("frequency (Hz)")
    _ax_response.set_ylabel("gain (dB), single pass")
    _ax_response.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(
    KDE_BANDWIDTHS_SIGMA,
    REFERENCE_ALIGN_MS,
    detections_by_cutoff,
    filtered_by_cutoff,
    focus_electrode,
    focus_kilosort_units,
    focus_lighthouse_units,
    sample_rate,
):
    mo.stop(
        None in (KDE_BANDWIDTHS_SIGMA, REFERENCE_ALIGN_MS),
        mo.md("Set KDE_BANDWIDTHS_SIGMA, REFERENCE_ALIGN_MS."),
    )
    _align_samples = round(REFERENCE_ALIGN_MS * sample_rate / 1000)
    _reference_units = [("lighthouse", u) for u in focus_lighthouse_units] + [
        ("kilosort", u) for u in focus_kilosort_units
    ]
    _n_cutoffs = len(filtered_by_cutoff)
    _fig, _axes = plt.subplots(
        2, _n_cutoffs, sharex="col", squeeze=False,
        figsize=(6 * _n_cutoffs, 6),
        gridspec_kw={"height_ratios": [4, max(1, len(_reference_units)) * 0.3]},
    )
    for _column, (_cutoff, _filtered) in enumerate(filtered_by_cutoff.items()):
        _times, _amplitudes, _noise_sigma = detections_by_cutoff[_cutoff]
        _ax_hist, _ax_rug = _axes[0, _column], _axes[1, _column]
        _grid = np.linspace(_amplitudes.min(), _amplitudes.max(), 1000)
        # Display-only binning: 200 bins over the crossing range.
        _ax_hist.hist(_amplitudes, bins=200, density=True, color="0.8")
        _curves = {
            "scott": gaussian_kde(_amplitudes, bw_method="scott")(_grid),
            "silverman": gaussian_kde(_amplitudes, bw_method="silverman")(_grid),
        }
        # gaussian_kde's scalar bw_method multiplies std(ddof=1); convert widths.
        _amplitude_std = _amplitudes.std(ddof=1)
        for _width in KDE_BANDWIDTHS_SIGMA:
            _factor = _width * _noise_sigma / _amplitude_std
            _curves[f"{_width} σ"] = gaussian_kde(_amplitudes, bw_method=_factor)(
                _grid
            )
        for _index, (_name, _density) in enumerate(_curves.items()):
            _ax_hist.plot(_grid, _density, color=SERIES_COLORS[_index],
                          linewidth=1.2, label=_name)
        _ax_hist.set_yscale("log")
        _ax_hist.set_title(
            f"{_cutoff} Hz: {len(_times):,} crossings, σ = {_noise_sigma:.1f}"
        )
        _ax_hist.legend(fontsize=8)
        for _row, (_source, _unit) in enumerate(_reference_units):
            _unit_amplitudes = reference_amplitudes(
                _filtered, _unit["spike_times"], _align_samples
            )
            _ax_rug.vlines(_unit_amplitudes, _row - 0.4, _row + 0.4,
                           color=SOURCE_COLORS[_source], alpha=0.3, linewidth=0.5)
        _ax_rug.set_yticks(range(len(_reference_units)))
        _ax_rug.set_yticklabels(
            [f"{s[:2].upper()} {u['unit_id']}" for s, u in _reference_units],
            fontsize=7,
        )
        _ax_rug.set_xlabel("amplitude (ADC, positive = negative peak)")
    _axes[0, 0].set_ylabel("density")
    _fig.suptitle(f"electrode {focus_electrode}")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(
    REFERENCE_ALIGN_MS,
    focus_electrode,
    focus_kilosort_units,
    focus_lighthouse_units,
    raw_traces,
    sample_rate,
):
    mo.stop(REFERENCE_ALIGN_MS is None, mo.md("Set REFERENCE_ALIGN_MS."))
    _align_samples = round(REFERENCE_ALIGN_MS * sample_rate / 1000)
    # Old method on the focus electrode, old constants. Differences from the old
    # code: float mean subtraction (old truncated to int16) and float output.
    _filtered = highpass(raw_traces[focus_electrode], OLD_SAMPLE_RATE_HZ,
                         OLD_CUTOFF_HZ, OLD_FILTER_ORDER)
    _times, _amplitudes, _noise_sigma = detect_crossings(
        _filtered, OLD_THRESHOLD_K, OLD_PEAK_DISTANCE_SAMPLES
    )
    _grid = np.linspace(_amplitudes.min(), _amplitudes.max(), OLD_GRID_POINTS)
    _density = gaussian_kde(_amplitudes, bw_method="scott")(_grid)
    _density_norm = _density / _density.max()
    _valleys, _ = signal.find_peaks(-_density_norm, prominence=OLD_VALLEY_PROMINENCE)
    _peaks, _ = signal.find_peaks(_density_norm)
    # Dip ratio: valley density / lower of the nearest local maxima on each side.
    _dip_ratios = []
    for _valley in _valleys:
        _left = _peaks[_peaks < _valley]
        _right = _peaks[_peaks > _valley]
        if len(_left) == 0 or len(_right) == 0:
            _dip_ratios.append(np.nan)
            continue
        _lower_peak = min(_density_norm[_left[-1]], _density_norm[_right[0]])
        _dip_ratios.append(_density_norm[_valley] / _lower_peak)
    _fig, _ax = plt.subplots(figsize=(10, 4))
    _ax.plot(_grid, _density_norm, color="0.3", linewidth=1.0)
    for _valley, _ratio in zip(_valleys, _dip_ratios):
        _accepted = _ratio < OLD_BOUNDARY_CUTOFF
        _ax.axvline(_grid[_valley], color="0.2" if _accepted else "0.7",
                    linestyle="-" if _accepted else ":", linewidth=1.0)
        _ax.annotate(f"{_ratio:.2f}", (_grid[_valley], _density_norm[_valley]),
                     textcoords="offset points", xytext=(3, 6), fontsize=8)
    for _source, _units in [("lighthouse", focus_lighthouse_units),
                            ("kilosort", focus_kilosort_units)]:
        for _unit in _units:
            _unit_amplitudes = reference_amplitudes(
                _filtered, _unit["spike_times"], _align_samples
            )
            _ax.axvline(np.median(_unit_amplitudes), color=SOURCE_COLORS[_source],
                        linewidth=0.8, alpha=0.7)
    _ax.set_yscale("log")
    _ax.set_xlabel("amplitude (ADC)")
    _ax.set_ylabel("normalized density (scott)")
    _ax.set_title(
        f"old method, electrode {focus_electrode}: solid = dip < "
        f"{OLD_BOUNDARY_CUTOFF}; colored = reference unit median amplitude"
    )
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(
    DEAD_TIME_MS,
    FILTER_ORDER,
    HIGHPASS_CUTOFFS_HZ,
    REFERENCE_ALIGN_MS,
    THRESHOLD_K,
    kilosort_units,
    lighthouse_units,
    n_samples,
    raw_traces,
    sample_rate,
):
    mo.stop(
        None in (HIGHPASS_CUTOFFS_HZ, FILTER_ORDER, THRESHOLD_K, DEAD_TIME_MS,
                 REFERENCE_ALIGN_MS),
        mo.md("Set the filter, detection and REFERENCE_ALIGN_MS parameters."),
    )
    _dead_time_samples = round(DEAD_TIME_MS * sample_rate / 1000)
    _tolerance_samples = round(REFERENCE_ALIGN_MS * sample_rate / 1000)
    _duration_s = n_samples / sample_rate
    _rows = []
    for _electrode, _raw in raw_traces.items():
        _lh_times = merged_spike_times(units_on_electrode(lighthouse_units, _electrode))
        _ks_times = merged_spike_times(units_on_electrode(kilosort_units, _electrode))
        for _cutoff in HIGHPASS_CUTOFFS_HZ:
            _filtered = highpass(_raw, sample_rate, _cutoff, FILTER_ORDER)
            _times, _, _noise_sigma = detect_crossings(
                _filtered, THRESHOLD_K, _dead_time_samples
            )
            _rows.append(
                {
                    "electrode": _electrode,
                    "cutoff (Hz)": _cutoff,
                    "noise σ (ADC)": round(float(_noise_sigma), 2),
                    "crossings": len(_times),
                    "rate (Hz)": round(len(_times) / _duration_s, 1),
                    "matched lighthouse": fraction_matched(
                        _times, _lh_times, _tolerance_samples
                    ),
                    "matched kilosort": fraction_matched(
                        _times, _ks_times, _tolerance_samples
                    ),
                }
            )
    mo.ui.table(_rows, selection=None)
    return


@app.cell
def _():
    mo.md(r"""
    ## Interpretation
    """)
    return


if __name__ == "__main__":
    app.run()
