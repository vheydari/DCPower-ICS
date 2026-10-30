# DCPower-ICS: A Labeled ICS Dataset for Data Center Power Infrastructure

Release: **v1.1.0**. Dataset version DOI: [10.5281/zenodo.23810720](https://doi.org/10.5281/zenodo.23810720).

The version-specific code DOI is assigned by the existing Zenodo–GitHub integration when this release is published. Obtain it from the [v1.1.0 release metadata](https://github.com/vheydari/DCPower-ICS/releases/tag/v1.1.0); the release tag identifies the archived source. The dataset DOI is reserved during preparation and resolves after publication.

**DCPower-ICS** is a fully synthetic labeled ICS anomaly detection benchmark for data center power infrastructure, covering utility feed, PCC breaker, ATS, backup generators, BESS, UPS, IT load, cooling load, and sheddable load in a reduced-order physics-informed simulator.

This repository contains only the code needed to reproduce the paper dataset, validate the released files, run the baseline sanity checks, and launch the live baseline demo. The generated CSV dataset should be downloaded from or archived through Zenodo rather than committed to GitHub.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements-repro.txt

# 2. Generate the paper dataset: 24h train + 24h test at 1 Hz
python generate_dataset.py --train-hours 24 --test-hours 24 --seed 42 --out-dir dcpower_dataset

# 3. Validate and explore the generated dataset
python validate_eda_dcpower.py --data-dir dcpower_dataset

# 4. Run the paper evaluation, exclusions, references and independent audit
python revision/reproduce.py --output reproduced

# 5. Optional demo dependencies and launch (not the paper evaluation)
pip install -r requirements.txt
python api_server_baselines.py --data-dir dcpower_dataset --host 127.0.0.1 --port 5003
```

Open `http://127.0.0.1:5003` after starting the demo server.

## Repository Contents

```text
dcpower-ics/
├── README.md
├── LICENSE
├── requirements.txt
├── Procfile
├── plant_model.py              # reduced-order simulator; standard library only
├── scenario_library.py         # 22 scenario metadata definitions
├── generate_dataset.py         # train/test generation and metadata writing
├── validate_eda_dcpower.py     # integrity checks and exploratory plots
├── evaluate_baselines.py       # five unsupervised baseline sanity checks
├── api_server_baselines.py     # Flask backend for live demo
└── dcpower_demo.html           # interactive schematic frontend
```

## Dataset Structure

```text
dcpower_dataset/
├── dcpower_train.csv      # 86,400 rows; all label=0; includes planned maintenance windows
├── dcpower_test.csv       # 86,400 rows; normal windows + labeled fault windows
└── dcpower_meta.json      # dataset card, scenario catalogue, event logs, generation parameters
```

Each CSV has 43 columns: `timestamp`, 40 numeric process variables, `label`, and `attack_scenario`.

## Benchmark Design

DCPower-ICS follows the two-part design described in the manuscript:

1. **Fault detection:** the test split alternates normal windows and labeled fault/anomaly windows. Test normal windows do not include scheduled maintenance, but may contain recovery from prior scenarios.
2. **Maintenance robustness:** planned generator load tests, UPS bypass windows, and brief utility-outage drills appear in the training split and are labeled normal. These windows can be used to evaluate maintenance-mode false-alarm behavior.

## Scenario Catalogue

The dataset includes 22 labeled fault/anomaly scenarios across four categories:

| Category | Scenarios |
|---|---|
| Maintenance (archived metadata) | `GEN_EFF_LOSS`, `GEN_START_DELAY`, `BREAKER_POSITION_MISMATCH`, `ATS_SLOW_TRANSFER`, `BATTERY_DEGRADATION`, `SOC_CAL_DRIFT`, `COOLING_EFF_LOSS`, `PCC_METER_BIAS`, `BUS_VOLTAGE_FREEZE`, `UPS_BYPASS_STUCK` |
| Configuration (archived metadata) | `WRONG_ATS_TIMING`, `WRONG_BATT_SETPOINT`, `LOAD_SHED_MISCONFIG`, `SWAPPED_SENSOR_MAPPING`, `BYPASS_LEFT_ENABLED` |
| Cyber (archived metadata) | `BREAKER_STATUS_SPOOF`, `POWER_METER_SPOOF`, `COORDINATED_MASKING`, `STEALTH_GEN_BIAS`, `FALSE_HEALTHY_SUBSYSTEM` |
| Operations (archived metadata) | `GRID_DISTURBANCE`, `UNSCHEDULED_BLACK_START` |

Planned maintenance events are not fault scenarios and are labeled normal.

## Baselines

`evaluate_baselines.py` runs the five unsupervised baseline sanity checks reported in the paper:

- Isolation Forest
- One-Class SVM
- Local Outlier Factor
- PCA reconstruction
- MLP AutoEncoder

The default threshold is the 95th percentile of fitting anomaly scores (`--contamination 0.05`): full training for Isolation Forest/PCA/MLP, and deterministic 10,000/20,000-row fitting subsets for SVM/LOF. Per-scenario outputs explicitly name `segment_recall`; the full report also provides point-wise scores with the common normal-reference rows. These results are intended as technical validation/sanity checks, not optimized leaderboard claims.

## Corrected release and evaluation scope

The normal test reference periods are grid-connected; some scripted scenarios change utility or operating mode. Results do not establish fault discrimination under arbitrary legitimate modes. Generator-test and brief-outage events use the same utility-interruption mechanism with different duration/recovery schedules; UPS bypass is the other distinct maintenance intervention. Shedding during outages is automatic. The raw 40-channel schema, scenario identifiers and binary labels remain unchanged.

The ATS timer accumulates during maintenance utility interruptions and resets on return to utility. Nominal generator start delay is zero; nonzero delay uses command-on elapsed time independent of scenario age. The named GEN_START_DELAY fault retains its scenario-age gate, including when activation follows an existing generator command. Regression tests preserve the original scripted fault trajectories.

The primary evaluation excludes all positive rows of FALSE_HEALTHY_SUBSYSTEM (an unexported string with no direct numeric effect). It retains 243 windows / 31,811 positives and all 53,054 normal rows. The raw all-22-scenario comparison is secondary. BREAKER_POSITION_MISMATCH and BREAKER_STATUS_SPOOF map to one BREAKER_OPEN_REPORTED_CLOSED class; both event sets remain binary positives. Multiclass users cannot infer the alleged physical/cyber intent from numeric channels.

A separate sensitivity excludes only normal-labeled rows in [event end, event end+60 s). It removes 15,183 normal rows, never active faults, and does not repair recovery dynamics. Four inclusion masks and the class mapping are supplied by revision/evaluate_release.py. No labels are silently changed.

See revision/README.md for exact protocols. Maintenance fitting/scoring uses training rows; FAR is an in-sample diagnostic, not held-out generalization. The three-flag and grid-envelope rules expose structural shortcuts. Point adjustment credits entire events after one positive-row flag and can overstate timeliness; the first subsequent normal row cannot credit an event. Metrics are sanity checks, not a leaderboard.

The simulator is synthetic and uncalibrated. Voltage/frequency remain algebraic heuristics without swing/governor/AVR dynamics, and the frequency imbalance offset has a nonphysical sign. Exact bus power balance is not enforced. This release does not validate electrical transients, power quality, protection or standards compliance. The ATS correction does not remove those limitations.

Use Python 3.12.14 and requirements-repro.txt for numerical reproduction. Seeds 42,123,777 vary generated data; detector seed stays42. Run python -m unittest discover -s tests -v. CHANGELOG.md documents the correction and preserved original releases.

## Live Demo

The local demo is optional. No hosted demo is asserted to run this corrected release.

The demo uses this simulator and five detector families, but subsamples training to 20,000 rows and has a separate fallback training path. Its scores are illustrative and do not reproduce the manuscript tables. Each browser session receives an isolated simulation state.

> **Note:** The live demo is provided as a non-archival illustration only. It is not required to reproduce the dataset, validation checks, or baseline results. For reproducibility, use the Zenodo dataset DOI and the archived code release described in the paper.

To run the demo locally:

```bash
python api_server_baselines.py --data-dir dcpower_dataset --host 127.0.0.1 --port 5003
```

## License

Code is released under the MIT License. The dataset files should be cited from the archived Zenodo dataset record described in the paper.
