import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium")

with app.setup:
    import pickle
    from pathlib import Path
    from warnings import warn

    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import visionloader as vl

    import lighthouse.lighthouse_core as lc 
    from retinanalysis.classes.mea_pipeline import (
        create_mea_pipeline,
        MEAPipeline,
    )
    from retinanalysis._config import config
    from utils.defocus_utils import sort_defocus_datafiles
    from utils.plotting_utils import _del_empty_axes as del_empty_axes

    plt.style.use(
        Path.home()/'UW/core_repositories/Defocus-Analysis/plotting/mpl_style_files/pres light.mplstyle'
    )

@app.cell(hide_code=True)
def _():
    raw_dir = Path(config.RAW_DIR)

    available_experiments = sorted([_e.stem for _e in raw_dir.iterdir()])
    experiment_selector = mo.ui.dropdown(
        label='Experiment:',
        options=available_experiments,
        value='20260810C' if '20260810C' in available_experiments else available_experiments[0],
    )

    return experiment_selector, raw_dir


@app.cell(hide_code=True)
def _(raw_dir: Path, experiment_selector: mo.ui.dropdown):

    exp_name = experiment_selector.value
    available_datafiles = sorted([_d.stem for _d in (raw_dir / exp_name).iterdir()])

    datafile_selector = mo.ui.dropdown(
        label='Datafile:',
        options=available_datafiles,
        value=available_datafiles[0],
    )

    return exp_name, datafile_selector


@app.cell(hide_code=True)
def _(
    experiment_selector: mo.ui.dropdown,
    datafile_selector: mo.ui.dropdown,
):
    datafile = datafile_selector.value

    run_button = mo.ui.run_button(
        label='Run Lighthouse Analysis'
    )

    mo.hstack([
        experiment_selector,
        datafile_selector,
        run_button,
    ], align='center', justify='center')

    return run_button, datafile

@app.cell(hide_code=True)
def _(
    exp_name: str,
    datafile: str,
):

    group_idx = None 
    defocus_data = pd.read_parquet(
        Path.home() / 'UW/core_repositories/Defocus-Analysis/data/defocus_data.parquet'
    )

    _mask = defocus_data['exp_name'] == exp_name
    defocus_data = defocus_data.loc[_mask]
    _df_list = [list(_df) for _df in defocus_data['datafiles']]
    _mask = [any(_df == datafile for _df in _lsdf) for _lsdf in _df_list]
    defocus_data = defocus_data.loc[_mask]
    if len(defocus_data) == 0:
        warn(
            f'Could not get a defocus group index for {exp_name} {datafile}.'
        )
    else:
        group_idx = defocus_data['group_idx'].item()

    if group_idx is None:
        best_chunk = None
    else:
        _best_chunks = pickle.load(
            open(Path.home() / 'UW/core_repositories/Defocus-Analysis/data/best_chunks.pkl', 'rb')
        )
        best_chunk = _best_chunks[exp_name][group_idx]
        print(f'Using best noise chunk: {best_chunk}')

    return group_idx, best_chunk


@app.cell(hide_code=True)
def _(exp_name: str, datafile: str, best_chunk: str, run_button: mo.ui.run_button):

    mo.stop(
        not run_button.value,
        mo.md('Click Button to Run Analysis')
    )
    
    config.set_profile('linux_ssd')
    pipeline = create_mea_pipeline(exp_name, datafile, analysis_chunk_name = best_chunk, verbose=False)

    # electrodes = list(np.arange(1,5).astype(int))
    electrodes = None
    lh_data = lc.run_lighthouse_pipeline(
        exp_name=exp_name,
        datafile=datafile,
        electrodes=electrodes,
        boundary_cutoff=0.25,
        overwrite_ks_files=True,
    )

    return (
        lh_data,
        electrodes,
        pipeline,
    )


@app.cell(hide_code=True)
def _(
    lh_data: lc.LH_Exp_Data,
    electrodes: list[int] | None,
):
    if electrodes is None:
        _electrodes = np.arange(1,52).astype(int)
    else:
        _electrodes = electrodes

    _cols = 4
    _rows = np.ceil(len(_electrodes)/_cols).astype(int)
    _fig, _ax = plt.subplots(
        ncols=_cols,
        nrows=_rows,
        figsize=(4*_cols, 3*_rows),
        layout='constrained',
    )
    _ax = _ax.flatten()

    n_bins = 75
    for _idx, el in enumerate(_electrodes):
        if el in lh_data.amplitudes:
            amps = lh_data.amplitudes[el]
            bin_edges = np.linspace(np.min(amps), np.max(amps), n_bins)
            _ax[_idx].hist(amps, bins=bin_edges, density=True)
            _offset = 0 
            for b_idx, boundary in enumerate(lh_data.boundaries[el]):
                _ax[_idx].axvline(boundary, color ='r', linestyle='--')
                _ylim = _ax[_idx].get_ylim()[1]
                _ax[_idx].text(boundary+10, _ylim/2+_offset, f'{lh_data.quality[el][b_idx]:.3f}')
                _offset += 0.005
            _ax[_idx].set_title(f'Electrode {el}')
        else:
            _ax[_idx].text(
                x=0.5,
                y=0.5,
                s='No LH Units',
                verticalalignment='center',
                horizontalalignment='center',
            )
            _ax[_idx].grid(False)
            _ax[_idx].set_title(f'Electrode {el}')
            _ax[_idx].set_axis_off()

    del_empty_axes(_fig, _ax, _rows, _cols, len(_electrodes))

    mo.vstack([
        _fig,
    ])

    return


@app.cell(hide_code=True)
def _(
    lh_data: lc.LH_Exp_Data,
    pipeline: MEAPipeline,
    exp_name: str,
    datafile: str,
):

    unit_ids = lh_data.unit_ids
    emap = lh_data.electrode_map

    if len(unit_ids) > 50:
        _unit_ids = unit_ids[0:50]
    else:
        _unit_ids = unit_ids

    _cols = 3
    _rows =  len(_unit_ids)
    _fig, _ax = plt.subplots(
        ncols=_cols,
        nrows=_rows,
        figsize=(6*_cols, 3.5*_rows),
        layout='constrained',
    )

    ei_path = Path('/media/drezeanu/MEA_SSD/lighthouse') / exp_name / datafile / 'kilosort2.5'

    with vl.EIReader(str(ei_path), datafile) as eir:
        lh_EIs = eir.get_all_eis_by_cell_id()

    for _idx, _id in enumerate(_unit_ids):
        protocol_match, protocol_corr = lh_data.protocol_matches[_id]
        noise_match, noise_corr = lh_data.noise_matches[_id]
        protocol_ei = np.max(pipeline.resp.d_EIs[protocol_match], axis=1)
        noise_ei = np.max(pipeline.analysis_chunk.d_EIs[noise_match], axis=1)
        _lhei = np.max(lh_EIs[_id].ei, axis=1)

        _ax[_idx,0].scatter(emap[:,0], emap[:,1], s=_lhei, c=_lhei, cmap='viridis')
        _ax[_idx,0].set_title(f'Lighthouse EI | Electrode {lh_data.electrode_dict[_id]}')
        _ax[_idx,1].scatter(emap[:,0], emap[:,1], s=protocol_ei, c=protocol_ei, cmap='viridis')
        _ax[_idx,1].set_title(f'Protocol Match EI | Corr ={protocol_corr:.2f}')
        _ax[_idx,2].scatter(emap[:,0], emap[:,1], s=noise_ei, c=noise_ei, cmap='viridis')
        _ax[_idx,2].set_title(f'Noise Match EI | Corr ={noise_corr:.2f}')

    _fig.suptitle('EI Comparison', fontsize=18)

    mo.vstack([
        _fig
    ])

    return


@app.cell(hide_code=True)
def _(unit_ids: list[int]):

    mo.md(f'##Found {len(unit_ids)} Lighthouse Units')

    return



@app.cell(hide_code=True)
def _():


    refresh_analysis = mo.ui.run_button(
        label='Refresh analysis'
    )

    mo.vstack([
        refresh_analysis
    ], align='center', justify='center')

    return refresh_analysis

@app.cell(hide_code=True)
def _(
    exp_name: str,
    datafile: str,
    best_chunk: str,
    refresh_analysis: mo.ui.run_button,
):

    mo.stop(
        not refresh_analysis.value,
        mo.md('Click Refresh')
    )

    config.set_profile('linux_lighthouse')
    print(config.DATA_DIR)

    test_pipeline = create_mea_pipeline(exp_name, datafile, analysis_chunk_name=best_chunk)

    return test_pipeline


@app.cell(hide_code=True)
def _(test_pipeline: MEAPipeline):

    available_types = list(np.unique(test_pipeline.resp.df_spike_times['cell_type']))
    analysis_cell_type = mo.ui.dropdown(
        label='Cell type:',
        options=available_types,
        value = 'OffP' if 'OffP' in available_types else available_types[0]
    )

    mo.hstack([
        analysis_cell_type
    ], align='center', justify='center')

    return analysis_cell_type


@app.cell(hide_code=True)
def _(test_pipeline: MEAPipeline, analysis_cell_type: mo.ui.dropdown):

    cell_type = analysis_cell_type.value
    filtered_df = test_pipeline.resp.df_spike_times.loc[test_pipeline.resp.df_spike_times['cell_type'] == cell_type]

    mo.vstack([
        mo.md(f'### Found {len(filtered_df)} {cell_type}s'),
        filtered_df.reset_index(),
    ])

    return

if __name__ == "__main__":
    app.run()
