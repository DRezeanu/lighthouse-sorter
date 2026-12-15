Verbatim copies from Defocus-Analysis @ 0c8e5e1, kept as reference only (not packaged):

- lighthouse_pipeline.py: marimo notebook (notebooks/lighthouse_pipeline.py) showing how the
  pipeline was driven in Defocus-Analysis. Depends on retinanalysis/visionloader/matplotlib.
- lighthouse_core.py, lighthouse_utils.py: lighthouse/lighthouse_core.py and
  utils/lighthouse_utils.py from the same commit. Moved here from src/lighthouse_sorter/ in
  Phase 2 of the v0.1.0-core campaign; the new modules are written from stubs.
  rank_valleys (dip ratio) is expected to move into cluster.py largely unchanged in Phase 5;
  clean_raw_trace is rewritten in Phase 4 (see the campaign plan's known issues).
