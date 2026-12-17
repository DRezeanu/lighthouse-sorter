import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from lighthouse_sorter.cluster import _coincidence_fraction as coincidence_fraction

    return coincidence_fraction, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    stage = mo.ui.radio(
        ["1 · Spikes", "2 · Differences", "3 · Sliding sum", "4 · Scores"],
        value="1 · Spikes",
        inline=True,
    )
    example = mo.ui.dropdown(
        ["Fixed delay", "Small jitter", "Scattered delays", "Two partners"],
        value="Small jitter",
        label="Partner train",
    )
    inspect_spike = mo.ui.slider(
        1, 32, value=1, show_value=True, label="Reference spike"
    )
    lag = mo.ui.slider(
        -40, 40, value=10, show_value=True, label="Lag (samples)", debounce=True
    )
    tolerance = mo.ui.slider(
        0, 12, value=2, show_value=True, label="Half-window (samples)", debounce=True
    )
    spike_controls = mo.hstack([inspect_spike], justify="start")
    lag_controls = mo.hstack([lag, tolerance], justify="start", wrap=True)

    mo.vstack([
        mo.md("""
        # Do the spikes share a delay?
        Follow one pair from a timestamp to a histogram bin, then see how that
        bin contributes to several lags. Start with **Small jitter** and move
        through the four views. Each train has 32 synthetic spikes at 20 kHz
        (20 samples per ms).
        """),
        stage,
        example,
    ])
    return example, inspect_spike, lag, lag_controls, spike_controls, stage, tolerance


@app.cell(hide_code=True)
def _(stage):
    view = int(stage.value[0])
    return (view,)


@app.cell(hide_code=True)
def _(example, np):
    # Preserve the four timestamps from the worked example.
    shorter = np.arange(100, 6500, 200)
    _offsets = {
        "Fixed delay": [10],
        "Small jitter": [10, 10, 10, 10, 8, 9, 11, 12],
        "Scattered delays": [-30, -10, 10, 30],
        "Two partners": [10],
    }
    longer = shorter + np.resize(_offsets[example.value], shorter.size)
    if example.value == "Two partners":
        # Move the final partner to 20 samples before the first one.
        longer = np.sort(np.append(longer[:-1], shorter[0] - 10))
    return longer, shorter


@app.cell(hide_code=True)
def _(longer, np, shorter, tolerance):
    lag_samples = 40
    window_samples = tolerance.value
    max_diff = lag_samples + window_samples
    lower_indices = np.searchsorted(longer, shorter - max_diff, side="left")
    upper_indices = np.searchsorted(longer, shorter + max_diff, side="right")

    differences = []
    for _spike, _lower, _upper in zip(shorter, lower_indices, upper_indices):
        differences.append(longer[_lower:_upper] - _spike)
    diffs = np.concatenate(differences)
    return (
        differences,
        diffs,
        lag_samples,
        lower_indices,
        max_diff,
        upper_indices,
        window_samples,
    )


@app.cell(hide_code=True)
def _(diffs, lag_samples, max_diff, np, window_samples):
    offsets = np.arange(-max_diff, max_diff + 1)
    histogram = np.bincount(diffs + max_diff, minlength=len(offsets))

    kernel = np.ones(2 * window_samples + 1, dtype=int)
    sliding_sum = np.convolve(histogram, kernel, mode="valid")
    lags = np.arange(-lag_samples, lag_samples + 1)
    return histogram, lags, offsets, sliding_sum


@app.cell(hide_code=True)
def _(coincidence_fraction, lags, longer, np, shorter, sliding_sum, window_samples):
    pair_scores = sliding_sum / len(shorter)
    reference_scores = np.array([
        coincidence_fraction(shorter, longer, window_samples, int(_lag))
        for _lag in lags
    ])
    return pair_scores, reference_scores


@app.cell(hide_code=True)
def _(mo):
    from io import BytesIO as _ImageBuffer

    def panel(title, explanation, figure, detail, arrays):
        image = _ImageBuffer()
        figure.savefig(image, format="png", dpi=140)
        return mo.vstack([
            mo.md(f"## {title}"),
            mo.md(explanation),
            mo.image(image.getvalue(), width="100%", alt=title),
            mo.md(detail),
            mo.accordion({"Inspect the arrays": mo.md(f"```text\n{arrays}\n```")}),
        ])

    return (panel,)


@app.cell(hide_code=True)
def _(plt):
    blue = "#245793"
    orange = "#BF4B1B"

    def make_plot():
        figure, axes = plt.subplots(
            2, 1, figsize=(11, 6.5), layout="constrained"
        )
        plt.close(figure)
        for axis in axes:
            axis.tick_params(labelsize=14)
            axis.xaxis.label.set_size(16)
            axis.yaxis.label.set_size(16)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", alpha=0.2)
        return figure, axes

    return blue, make_plot, orange


@app.cell(hide_code=True)
def _(mo, spike_controls, view):
    mo.stop(view > 2)
    mo.vstack([spike_controls])
    return


@app.cell(hide_code=True)
def _(
    blue,
    differences,
    histogram,
    inspect_spike,
    longer,
    lower_indices,
    make_plot,
    max_diff,
    mo,
    np,
    offsets,
    orange,
    panel,
    shorter,
    upper_indices,
    view,
):
    mo.stop(view > 2)
    _index = inspect_spike.value - 1
    _time = shorter[_index]
    _left = lower_indices[_index]
    _right = upper_indices[_index]
    _partners = longer[_left:_right]
    _diffs = differences[_index]
    _figure, (_top, _bottom) = make_plot()

    if view == 1:
        for _axis in (_top, _bottom):
            _axis.vlines(shorter, 0.7, 1.3, color=blue, linewidth=2)
            _axis.vlines(longer, -0.3, 0.3, color=orange, linewidth=2)
            _axis.axvspan(_time - max_diff, _time + max_diff, color=blue, alpha=0.1)
            _axis.set_yticks([0, 1], ["Partner", "Reference"])
            _axis.set_ylim(-0.6, 1.6)

        _top.set_xlabel("All spikes (samples)")
        _bottom.set_xlim(_time - 75, _time + 75)
        _bottom.set_xlabel("Selected spike and nearby partners (samples)")
        _title = "Which spikes could pair with this one?"
        _intro = f"""
        The blue band covers every lag we will try (±40 samples) plus the
        current tolerance on each side. The lower plot zooms in on spike
        **{_index + 1}** at sample **{_time}**. Try spike 5 next.
        """
        _detail = f"""
        The band runs from **{_time - max_diff} to {_time + max_diff}**.
        Two calls to `searchsorted` give the slice
        `longer[{_left}:{_right}]` → **`{_partners}`**.
        Both time boundaries count. The slice stops before index {_right}.
        """
        _arrays = (
            f"shorter\n{shorter}\nlonger\n{longer}\n"
            f"lower_indices\n{lower_indices}\nupper_indices\n{upper_indices}"
        )
    else:
        _top.axvline(0, color=blue, linestyle="--")
        for _row, _values in enumerate(differences, start=1):
            _top.scatter(_values, np.full(len(_values), _row), color=blue, s=25)
        _top.scatter(_diffs, np.full(len(_diffs), _index + 1), color=orange, s=85)
        _top.set_ylabel("Reference spike")
        _top.set_ylim(len(shorter) + 1, 0)
        _top.set_xlabel("Partner time − reference time (samples)")

        _bottom.bar(offsets, histogram, width=0.9, color=blue)
        _bins = _diffs + max_diff
        _bottom.bar(_diffs, np.ones(len(_bins)), bottom=histogram[_bins] - 1,
                    color=orange, width=0.9)
        _bottom.set_ylabel("Pairs")
        _bottom.set_xlabel("Observed difference (samples)")
        for _axis in (_top, _bottom):
            _axis.set_xlim(-max_diff - 1, max_diff + 1)

        _title = "Stack pairs with the same delay"
        _intro = f"""
        Set each reference spike to time zero. The orange points come from
        **`{_partners} − {_time} = {_diffs}`** samples. Positive means the
        partner came later. Look down each column to see how the bars form.
        """
        _detail = f"""
        `bincount` needs nonnegative indices. Adding {max_diff} moves the
        selected differences to indices **`{_bins}`**. Index {max_diff}
        represents zero delay. An empty slice contributes no points.
        """
        _arrays = (
            f"differences per spike\n{[list(map(int, d)) for d in differences]}\n"
            f"offsets\n{offsets}\nhistogram\n{histogram}"
        )

    mo.vstack([panel(_title, _intro, _figure, _detail, _arrays)])
    return


@app.cell(hide_code=True)
def _(lag_controls, mo, view):
    mo.stop(view < 3)
    mo.vstack([lag_controls])
    return


@app.cell(hide_code=True)
def _(
    blue,
    histogram,
    lag,
    lags,
    make_plot,
    mo,
    np,
    offsets,
    orange,
    pair_scores,
    panel,
    reference_scores,
    shorter,
    sliding_sum,
    view,
    window_samples,
):
    mo.stop(view < 3)
    _center = lag.value
    _position = _center - lags[0]
    _inside = np.abs(offsets - _center) <= window_samples
    _counts = histogram[_inside]
    _total = sliding_sum[_position]
    _figure, (_top, _bottom) = make_plot()

    _top.axvspan(_center - window_samples - 0.5, _center + window_samples + 0.5,
                 color=orange, alpha=0.13)
    _top.bar(offsets, histogram, color=np.where(_inside, orange, blue), width=0.9)
    _top.set_ylabel("Pairs")
    _top.set_xlabel("Observed difference (samples)")

    if view == 3:
        _bottom.plot(lags, sliding_sum, color=blue, linewidth=2)
        _bottom.scatter(_center, _total, color=orange, s=95, zorder=4)
        _bottom.set_ylabel("Pairs in window")
        _bottom.set_ylim(-1, max(sliding_sum) + 2)

        _title = "One window fills one point on the curve"
        _intro = f"""
        Move the lag by one sample. The orange band above covers differences
        **{_center - window_samples} through {_center + window_samples}**.
        Add the heights inside it to get the orange point below.
        """
        _detail = f"""
        **{' + '.join(map(str, _counts))} = {_total} pairs** at lag {_center:+}.

        Try a half-window of **0**, then **2**. Each 1 in `np.ones({len(_counts)})`
        keeps one bin in the sum. With `valid`, the window must fit completely
        inside the {len(histogram)} bins. That leaves {len(lags)} positions
        from −40 to +40. Try −40 to see why the extra bins matter.
        """
        _arrays = (
            f"offsets in window\n{offsets[_inside]}\ncounts\n{_counts}\n"
            f"histogram\n{histogram}\nlags\n{lags}\nsliding_sum\n{sliding_sum}"
        )
    else:
        _bottom.plot(lags, pair_scores, color=blue, linewidth=3, label="Pairs / 32")
        _bottom.plot(lags, reference_scores, "--", color=orange, linewidth=2,
                     label="Matched spikes / 32")
        _bottom.scatter(_center, pair_scores[_position], color=blue, s=80)
        _bottom.scatter(_center, reference_scores[_position], facecolors="none",
                        edgecolors=orange, s=160, linewidths=2)
        _bottom.set_ylabel("Score")
        _bottom.set_ylim(-0.05, 1.15)
        _bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35),
                       ncols=2, fontsize=14, frameon=False)

        _title = "How many spikes share this delay?"
        _intro = f"""
        At lag **{_center:+}** the histogram gives **{_total} pairs /
        {len(shorter)} = {pair_scores[_position]:.1%}**. Repeated
        `searchsorted` counts each reference spike once if it has any
        partner in the window, giving **{reference_scores[_position]:.1%}**.
        """
        _different = np.count_nonzero(pair_scores != reference_scores)
        _detail = f"""
        **Peak scores** · Pairs {pair_scores.max():.1%} · Matched spikes
        {reference_scores.max():.1%}. The curves differ at **{_different}**
        of {len(lags)} lags. Several lags can tie for the peak.

        Try **Two partners**, lag **0**, half-window **10**. Spike 1 has
        partners at −10 and +10, while spike 32 has none. Both endpoints
        count, so the histogram counts spike 1 twice. Reduce the half-window
        to 9 to see when the two methods agree again.
        """
        _arrays = (
            f"lags\n{lags}\npair_scores\n{pair_scores}\n"
            f"reference_scores\n{reference_scores}"
        )

    _bottom.axvline(_center, color=orange, linestyle=":", linewidth=1.5)
    _bottom.set_xlabel("Candidate lag (samples)")
    for _axis in (_top, _bottom):
        _axis.set_xlim(offsets[0] - 1, offsets[-1] + 1)

    mo.vstack([panel(_title, _intro, _figure, _detail, _arrays)])
    return


if __name__ == "__main__":
    app.run()
