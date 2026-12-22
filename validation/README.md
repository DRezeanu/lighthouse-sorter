# Local defocus validation

These scripts use the local SSD layout in `defocus.py` and the original
Kilosort `defocus.csv` for segment order and lengths. Wait for all transfers to
finish. From the Lighthouse repository, run each stage separately.

```bash
experiment=20250917C
scripts="$PWD/validation"
uv run --no-sync python validation/sort_defocus.py "$experiment" sort
(cd ../ra_testing && uv run --no-sync python "$scripts/vision_defocus.py" "$experiment" convert)
uv run --no-sync python validation/sort_defocus.py "$experiment" compare
(cd ../ra_testing && uv run --no-sync python "$scripts/vision_defocus.py" "$experiment" ei)
```

The second recording is `20260810C`. Conversion needs DataJoint, Java and
Vision.jar. It calls the chunk converter, which runs the individual datafile
conversions and merges their EIs. Use `check` in place of `convert` to verify
existing Vision files without regenerating them. This workflow assumes 20 kHz
and array 504, the array hardcoded by the current retinanalysis EI merger.

Results land under `lighthouse/data/sorted/<experiment>/<name>/lighthouse/`
on MEA_SSD. The defocus folder also contains the following validation outputs.

- `units.csv` and `candidates.npz` retain the native candidates, including
  excluded units. Cluster IDs start at zero. Add one for Vision cell IDs.
- `overlap.csv` compares all pairs on each electrode, including duplicates.
  Legacy modes are local to each electrode. Divide exact shared samples by
  each train's count separately to inspect splits and merges. A blank ID means
  no candidate on that side. No temporal tolerance or cell match cutoff is
  applied. Matched runs have their own cluster numbering.
- `ei_candidates.csv` gives the two highest finite Pearson correlations
  against Kilosort 2.5 per datafile, using flattened EIs and Vision IDs.
  Missing candidates stay blank. Rankings alone do not establish identity.

Both comparisons use the legacy defaults in the reference copy. The native
run uses current Lighthouse defaults. The matched run uses 300 Hz, mean
subtraction, 3.5 sigma, Scott bandwidth and a 0.30 valley cutoff. All three
use a minimum valley prominence of 0.002 times the maximum density on each
electrode. Set `SortParams(valley_prominence=0)` to reproduce the earlier
native run without prominence filtering. Integer truncation, rounded valley
ratios and one-sided selection remain specific to the legacy calculation.
Timings for the two
per-electrode paths exclude shared reads, deduplication and export.
