import marimo

__generated_with = "0.23.11"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import visionloader as vl
    from scipy import signal
    from scipy.stats import gaussian_kde
    from litkeio import LitkeReader

    RAW_ROOT = Path("/media/drezeanu/RawData/data/raw")
    LIGHTHOUSE_ROOT = Path("/media/drezeanu/MEA_SSD/lighthouse/data/sorted")
    KILOSORT_ROOT = Path("/media/drezeanu/MEA_SSD/mea_ssd/data/sorted")
    SORT_SUBFOLDER = "kilosort2.5"

    plt.rcParams.update({
        "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
        "legend.title_fontsize": 13, "figure.titlesize": 17,
    })

    DATASETS = [
        ("20260508C", "data004"),
        ("20260508C", "data007"),
        ("20250514C", "data003"),
        ("20260810C", "data013"),
    ]

    # Fixed series colors: identity follows the entity, never the cutoff count.
    SOURCE_COLORS = {"lighthouse": "C0", "kilosort": "C1"}
    SERIES_COLORS = ['C2', 'C3', 'C4', 'C5', 'C6']

    # Old Defocus-Analysis method, reproduced with its exact constants.
    OLD_SAMPLE_RATE_HZ = 20_000  # hard-coded in clean_raw_trace
    OLD_CUTOFF_HZ = 300
    OLD_FILTER_ORDER = 2
    OLD_THRESHOLD_K = 3.5
    OLD_PEAK_DISTANCE_SAMPLES = 20
    OLD_GRID_POINTS = 1000
    OLD_VALLEY_PROMINENCE = 0.002
    OLD_BOUNDARY_CUTOFF = 0.3


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Phase 1: exploration

    Settles three choices on real data: high-pass cutoff, density/KDE method,
    and how small a unit's amplitude mode sits next to the noise bulk.
    Old lighthouse units and KS2.5 units are references, not targets.
    """)
    return


@app.cell(hide_code=True)
def _():
    # Pair: Dragos fills these in. Downstream cells stop until they are set.
    HIGHPASS_CUTOFFS_HZ = [250, 300, 350] # list; plan candidates 150 / 300 / 500
    FILTER_ORDER = 2  # Butterworth order (single pass)
    THRESHOLD_K = 3  # detection threshold in noise sigmas
    DEAD_TIME_MS = 1.0  # minimum spacing between crossings; old code: 20 samples
    KDE_BANDWIDTHS_SIGMA = [0.5, 0.75, 1.0]  # fixed KDE widths, noise-sigma units
    PSD_WINDOW_S = 5  # seconds of raw data fed to Welch
    PSD_SEGMENT_S = 0.5  # Welch segment length in seconds
    REFERENCE_ALIGN_MS = 1.25  # +/- window around a reference spike time
    return (
        DEAD_TIME_MS,
        FILTER_ORDER,
        HIGHPASS_CUTOFFS_HZ,
        KDE_BANDWIDTHS_SIGMA,
        PSD_SEGMENT_S,
        PSD_WINDOW_S,
        REFERENCE_ALIGN_MS,
        THRESHOLD_K,
    )


@app.function(hide_code=True)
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


@app.function(hide_code=True)
def highpass(raw_trace, sample_rate, cutoff_hz, filter_order):
    """Mean-subtract in float, then zero-phase Butterworth high-pass."""
    sos = signal.butter(
        filter_order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos"
    )
    centered = raw_trace.astype(np.float32) - np.float32(raw_trace.mean())
    return signal.sosfiltfilt(sos, centered).astype(np.float32)


@app.function(hide_code=True)
def detect_crossings(filtered_trace, threshold_k, dead_time_samples):
    """Negative peaks below -k * MAD sigma; amplitudes returned positive."""
    noise_sigma = np.median(np.abs(filtered_trace)) / 0.6745
    crossing_times, _ = signal.find_peaks(
        -filtered_trace,
        height=threshold_k * noise_sigma,
        distance=max(1, dead_time_samples),
    )
    return crossing_times, -filtered_trace[crossing_times], noise_sigma


@app.function(hide_code=True)
def reference_amplitudes(filtered_trace, spike_times, align_samples):
    """Most negative filtered sample within +/- align window of each spike."""
    in_bounds = (spike_times >= align_samples) & (
        spike_times < len(filtered_trace) - align_samples
    )
    offsets = np.arange(-align_samples, align_samples + 1)
    windows = spike_times[in_bounds][:, None] + offsets[None, :]
    return -filtered_trace[windows].min(axis=1)


@app.function(hide_code=True)
def fraction_detected(reference_times, crossing_times, tolerance_samples):
    """Fraction of reference spikes with a crossing within tolerance."""
    if len(reference_times) == 0 or len(crossing_times) == 0:
        return np.nan
    insert_index = np.searchsorted(crossing_times, reference_times)
    left = crossing_times[np.clip(insert_index - 1, 0, len(crossing_times) - 1)]
    right = crossing_times[np.clip(insert_index, 0, len(crossing_times) - 1)]
    nearest = np.minimum(np.abs(reference_times - left),
                         np.abs(right - reference_times))
    return float(np.mean(nearest <= tolerance_samples))


@app.function(hide_code=True)
def units_on_electrode(units, electrode):
    return [unit for unit in units if unit["electrode"] == electrode]


@app.function(hide_code=True)
def merged_spike_times(units):
    if not units:
        return np.array([], dtype=np.int64)
    return np.sort(np.concatenate([unit["spike_times"] for unit in units]))


@app.cell(hide_code=True)
def _():
    dataset_dropdown = mo.ui.dropdown(
        options={f"{experiment} {datafile}": (experiment, datafile)
                 for experiment, datafile in DATASETS},
        value=f"{DATASETS[0][0]} {DATASETS[0][1]}",
        label="Dataset",
    )

    mo.vstack([
        dataset_dropdown,
    ])

    return (dataset_dropdown,)


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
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

    mo.vstack([
        electrode_table,
    ])

    return (electrode_table,)


@app.cell(hide_code=True)
def _():
    load_button = mo.ui.run_button(
        label="Load selected electrodes (whole datafile; can take minutes)"
    )
    mo.vstack([
        load_button,
    ])
    return (load_button,)


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
def _(n_samples, sample_rate, selected_electrodes):
    focus_dropdown = mo.ui.dropdown(
        options=selected_electrodes,
        value=selected_electrodes[0],
        label="Focus electrode",
    )
    trace_start = mo.ui.number(
        start=0, stop=n_samples / sample_rate, step=0.1, value=2.9,
        label="Trace start (s)",
    )
    trace_window = mo.ui.number(
        start=1, stop=10_000, step=1, value=150, label="Trace window (ms)",
    )

    mo.hstack([
        focus_dropdown,
        trace_start,
        trace_window,
    ], align="center", justify="center")

    return focus_dropdown, trace_start, trace_window


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
def _(
    FILTER_ORDER,
    THRESHOLD_K,
    datafile,
    detections_by_cutoff,
    experiment,
    filtered_by_cutoff,
    focus_electrode,
    focus_kilosort_units,
    focus_lighthouse_units,
    raw_traces,
    sample_rate,
    trace_start,
    trace_window,
):
    _first = int(trace_start.value * sample_rate)
    _last = _first + int(trace_window.value * sample_rate / 1000)
    _time_s = np.arange(_first, _last) / sample_rate
    _raw = raw_traces[focus_electrode][_first:_last].astype(np.float32)
    _references = {
        "lighthouse": merged_spike_times(focus_lighthouse_units),
        "kilosort": merged_spike_times(focus_kilosort_units),
    }
    _fig, _axes = plt.subplots(
        1 + len(filtered_by_cutoff), 1, sharex=True,
        figsize=(14, 3 * (1 + len(filtered_by_cutoff))),
        layout='constrained',
    )
    _axes[0].plot(_time_s, _raw - _raw.mean(), color="0.3", linewidth=0.6)
    _axes[0].set_ylabel("ADC")
    _axes[0].set_title("Unfiltered (mean-subtracted)", loc="left")
    for _index, (_cutoff, _filtered) in enumerate(filtered_by_cutoff.items()):
        _ax = _axes[_index + 1]
        _ax.plot(_time_s, _filtered[_first:_last],
                 color=SERIES_COLORS[_index], linewidth=0.6)
        _noise_sigma = detections_by_cutoff[_cutoff][2]
        _ax.axhline(-THRESHOLD_K * _noise_sigma, color="0.5", linestyle="--",
                    linewidth=0.8, label=f"threshold −{THRESHOLD_K}σ")
        _ax.set_ylabel("ADC")
        _ax.set_title(
            f"High-pass {_cutoff} Hz (Butterworth order {FILTER_ORDER}, zero-phase), "
            f"σ = {_noise_sigma:.1f} ADC",
            loc="left",
        )
    # Reference spike ticks along the top of every panel (axes-fraction y).
    for _ax in _axes:
        for (_source, _times), (_low, _high) in zip(
            _references.items(), [(0.9, 1.0), (0.8, 0.9)]
        ):
            _visible = _times[(_times >= _first) & (_times < _last)] / sample_rate
            _ax.vlines(_visible, _low, _high, transform=_ax.get_xaxis_transform(),
                       color=SOURCE_COLORS[_source], linewidth=1.0, label=_source)
    _axes[0].legend(title="reference spikes", loc="upper right")
    _axes[1].legend(loc="lower right")
    _axes[-1].set_xlabel("time (s)")
    _fig.suptitle(f"{experiment} {datafile}, electrode {focus_electrode}: traces")

    mo.vstack([
        _fig,
    ])
    return


@app.cell(hide_code=True)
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
    _fig, (_ax_psd, _ax_response) = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(14, 4),
        layout='constrained',
    )
    _ax_psd.loglog(_frequencies[1:], _power[1:], color="0.3", linewidth=0.8)
    _ax_psd.set_xlabel("frequency (Hz)")
    _ax_psd.set_ylabel("PSD (ADC$^2$/Hz)")
    _ax_psd.set_title(
        f"Unfiltered PSD (Welch, {PSD_SEGMENT_S} s segments, "
        f"first {PSD_WINDOW_S} s)",
        loc="left",
    )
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
    _ax_response.set_title(
        f"High-pass gain, Butterworth order {FILTER_ORDER}", loc="left"
    )
    _ax_response.legend(title="cutoff")
    _fig.suptitle(f"electrode {focus_electrode}: noise spectrum and filters")

    mo.vstack([
        _fig,
    ])
    return


@app.cell(hide_code=True)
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

    # Stacked layout: one (histogram, rug) pair per cutoff, top to bottom.
    _rug_height = max(1, len(_reference_units)) * 0.3
    _fig, _axes = plt.subplots(
        2 * _n_cutoffs, 1, squeeze=False,
        figsize=(12, (8 + _rug_height) * _n_cutoffs),
        gridspec_kw={"height_ratios": [4, _rug_height] * _n_cutoffs},
        layout='constrained',
    )

    for _position, (_cutoff, _filtered) in enumerate(filtered_by_cutoff.items()):
        _times, _amplitudes, _noise_sigma = detections_by_cutoff[_cutoff]
        _ax_hist = _axes[2 * _position, 0]
        _ax_rug = _axes[2 * _position + 1, 0]
        _ax_rug.sharex(_ax_hist)

        _grid = np.linspace(_amplitudes.min(), _amplitudes.max(), 1000)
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

        # Display-only binning: 200 bins over the crossing range.
        _ax_hist.hist(_amplitudes, bins=200, density=True, color="0.8")
        for _index, (_name, _density) in enumerate(_curves.items()):
            _ax_hist.plot(_grid, _density, color=SERIES_COLORS[_index],
                          linewidth=1.2, label=_name)

        _ax_hist.set_yscale("log")
        _ax_hist.set_ylabel("density (log)")
        _ax_hist.set_title(
            f"High-pass {_cutoff} Hz\n{len(_times):,} crossings, "
            f"σ = {_noise_sigma:.1f} ADC",
            loc="left",
        )
        _ax_hist.legend(title="KDE bandwidth")

        for _row, (_source, _unit) in enumerate(_reference_units):
            _unit_amplitudes = reference_amplitudes(
                _filtered, _unit["spike_times"], _align_samples
            )
            _ax_rug.vlines(_unit_amplitudes, _row - 0.4, _row + 0.4,
                           color=SOURCE_COLORS[_source], alpha=0.3, linewidth=0.5)

        _ax_rug.set_yticks(range(len(_reference_units)))
        _ax_rug.set_yticklabels(
            [f"{s[:2].upper()} {u['unit_id']}" for s, u in _reference_units],
            fontsize=10,
        )
        _ax_rug.set_xlabel("crossing amplitude (ADC, depth of negative peak)")
        _ax_rug.set_ylabel("reference\nunits", fontsize=11)

    _fig.suptitle(
        f"electrode {focus_electrode}: amplitude distributions per cutoff "
        "(rugs: LH = lighthouse, KS = kilosort spike amplitudes)"
    )

    mo.vstack([
        _fig
    ])
    return


@app.cell(hide_code=True)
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

    _fig, _ax = plt.subplots(figsize=(10, 6), layout='constrained')
    _ax.plot(_grid, _density_norm, color="0.3", linewidth=1.0)

    for _valley, _ratio in zip(_valleys, _dip_ratios):
        _accepted = _ratio < OLD_BOUNDARY_CUTOFF
        _ax.axvline(_grid[_valley], color="0.2" if _accepted else "0.7",
                    linestyle="-" if _accepted else ":", linewidth=1.0)
        _ax.annotate(f"{_ratio:.2f}", (_grid[_valley], _density_norm[_valley]),
                     textcoords="offset points", xytext=(3, 6), fontsize=11)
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
    _ax.set_ylabel("normalized density (Scott KDE)")
    _ax.set_title(
        f"Old method, electrode {focus_electrode}: {OLD_CUTOFF_HZ} Hz order "
        f"{OLD_FILTER_ORDER}, k = {OLD_THRESHOLD_K}; numbers are dip ratios",
        loc="left",
    )
    _ax.legend(handles=[
        Line2D([], [], color="0.2",
               label=f"valley, dip < {OLD_BOUNDARY_CUTOFF}"),
        Line2D([], [], color="0.7", linestyle=":", label="valley, rejected"),
        Line2D([], [], color=SOURCE_COLORS["lighthouse"],
               label="lighthouse unit median"),
        Line2D([], [], color=SOURCE_COLORS["kilosort"],
               label="kilosort unit median"),
    ], loc="upper right")

    mo.vstack([
        _fig,
    ])
    return


@app.cell(hide_code=True)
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
                    "lighthouse spikes": len(_lh_times),
                    "lighthouse detected": fraction_detected(
                        _lh_times, _times, _tolerance_samples
                    ),
                    "kilosort spikes": len(_ks_times),
                    "kilosort detected": fraction_detected(
                        _ks_times, _times, _tolerance_samples
                    ),
                }
            )

    mo.vstack([
        mo.ui.table(_rows, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Interpretation
    """)
    return


if __name__ == "__main__":
    app.run()
