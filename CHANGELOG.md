# v1.1.0 (prepared; not published)

- Correct maintenance ATS timer accumulation and reset on utility restoration; latch completed transfer until restoration.
- Use per-generator command-on elapsed time for configured start delays. The default zero-delay maintenance path already started generators; the correction also supports nonzero delays without active fault scenarios. Preserve tested fault timing, including GEN_START_DELAY and ATS_SLOW_TRANSFER.
- Rename load_shed_test to brief_utility_outage in event metadata and runner naming; scheduling, durations and utility-interruption mechanism remain unchanged. This is not a separate shed-only intervention.
- Regenerate seed42 training data and metadata. The test CSV remains byte-identical to v1.0.0. Raw CSV schema, scenario IDs, labels and event schedule are preserved.
- Exclude the signal-free FALSE_HEALTHY_SUBSYSTEM from primary evaluation; retain raw all-scenario results. Map the equivalent breaker IDs to a common mechanism class for multiclass analysis.
- Add three-flag/grid-envelope references and distinct60s normal-recovery sensitivity masks.
- Correct point-adjustment boundary handling: an alarm after an event cannot retroactively detect it.
- Recompute fitted baselines, maintenance ablations and three-seed sensitivities; retain unfavorable outcomes and convergence warnings.

Previous immutable dataset: https://doi.org/10.5281/zenodo.20358618; previous code: https://doi.org/10.5281/zenodo.20358594. The immediately preceding source state was b09f0b1f32258ea3341219183bca7091f6c04faf; its revision analyses were added after the original code archive. These are provenance records, not the dependencies for the corrected release.

The corrected release does not introduce validated voltage/frequency dynamics, exact energy balance, a new sensor schema or an operationally calibrated plant.
