---
name: ephys-data
description: Explore electrophysiology recordings (Neuropixels probes, units, cluster metrics, brain regions) in the ephys directory and Alyx insertions.
---

# Electrophysiology data

1. `describe_source(source="ephys")` gives the local recording inventory: count recording sessions (mouse/date) and probe recordings (mouse/date/probe) separately.
2. `search_data_catalog(query=..., source="ephys")` for field meanings (cluster metrics, labels, channels, regions).
3. Unit-level questions: `query_database(source="ephys_results", resource="**/alf/probe*/clusters.metrics.csv", sql=...)` — matching files are combined in table `data` with a `source_file` column (it gives mouse/date/probe). `ephys_results` holds the spike sorting written since 2026-12-10; `ephys` (coregistration_db) still holds older sortings, some computed on unfiltered data between 2026-09-17 and ~2026-12-10: say which one you used.
4. Heavy work (spike times, NPY arrays, spikepack) in `run_python` from the `ephys_results` path given by `list_sources`; load only what you need. Histology (`alf/probeXX/channel_locations.json`) and the alignment choice (`auto_alignment/probeXX/alignment_choice.json`) stay in `ephys`.
5. Alyx insertions are registered insertions, not proof that a local recording exists.

Report probes and units separately, and the quality filter used for "good" units.
