---
name: ephys-data
description: Explore electrophysiology recordings (Neuropixels probes, units, cluster metrics, brain regions) in the ephys directory and Alyx insertions.
---

# Electrophysiology data

1. `describe_source(source="ephys")` gives the local recording inventory: count recording sessions (mouse/date) and probe recordings (mouse/date/probe) separately.
2. `search_data_catalog(query=..., source="ephys")` for field meanings (cluster metrics, labels, channels, regions).
3. Unit-level questions: `query_database(source="ephys", resource="**/alf/probe*/clusters.metrics.csv", sql=...)` — matching files are combined in table `data` with a `source_file` column (it gives mouse/date/probe).
4. Heavy work (spike times, NPY arrays) in `run_python` from the ephys sandbox path; load only what you need.
5. Alyx insertions are registered insertions, not proof that a local recording exists.

Report probes and units separately, and the quality filter used for "good" units.
