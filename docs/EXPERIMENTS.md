# Experiment Reproduction Guide

All commands below assume the current directory is the repository root and the Python environment includes the local Cosys-AirSim client.

## 1. Farm layouts

| Case | Logical field | Unreal visual layout | Service times | Preparation command |
|---|---|---|---|---|
| PCP/LP full field | 15 × 12 | Mixed crops, 180 anchors | 1/3/5 s | `python prepare_standard_full_field_layout.py` |
| Controlled PCP/LP workload | 6 × 4 active subset | 15 × 12 task-structured field | 10/30/50 s | `python prepare_workload_demo_layout.py` |
| LP AirSim failures | 6 × 12 active subset | Standard 15 × 12 mixed field | Fixed 1.5 s delay | `python prepare_standard_full_field_layout.py` |
| Randomized failure study | 7 × 15 grid model | No Unreal runtime | Grid-model timing | None |

The service-time order is inspection, watering, and planting. The controlled workload demonstration deliberately amplifies durations to make independent UAV progress, waiting, task transfers, and LP helper behavior observable in a short recording.

## 2. Full-field AirSim missions

Run the standard farm preparation and Unreal builder before these missions.

```bash
python airsim_pcp_full_field_validation.py
python airsim_full_field_validation.py
```

Each mission must validate all of the following before it is appended to the result ledger:

- 100% coverage and 180 unique images.
- 180 camera-controlled actions and zero camera/action mismatches.
- Zero simulator collisions and zero revisits.
- Correct task totals from the independent perception manifest.
- Successful return, landing, disarming, and API release.

## 3. Controlled unequal workload

Run the workload farm preparation and Unreal builder before these missions.

```bash
python airsim_pcp_workload_validation.py
python airsim_lp_workload_validation.py
```

Both planners receive the same 24 crop tasks: eight inspections, eight watering tasks, and eight planting tasks. PCP retains fixed ownership and does not help. LP lets a UAV that finishes its own row safely claim unfinished work from the opposite end of another row.

Expected final comparison:

| Metric | PCP | LP |
|---|---:|---:|
| Service makespan | 400 s | 300 s |
| Total post-finish idle time | 480 s | 180 s |
| Task transfers | 0 | 4 |
| Helper crops | 0 | 4 |

## 4. AirSim failure recovery

Run the standard farm preparation and Unreal builder before each case.

```bash
python airsim_midmission_failure_validation.py --timing early
python airsim_midmission_failure_validation.py --timing middle
python airsim_midmission_failure_validation.py --timing late
```

The failed UAV is grounded and disarmed. The remaining LP UAVs recover its unfinished crop waypoints while preserving completed work and avoiding duplicate scans.

## 5. Randomized and sensitivity experiments

```bash
python -m Experiments.paper_experiments
python -m Experiments.failure_timing_experiments --trials 20
python -m Experiments.failure_timing_analysis
python -m Experiments.deployment_experiments
python -m Experiments.motion_experiments
python -m Experiments.statistical_analysis
```

The failure-timing suite produces 3,600 runs: two planners × three timing levels × three failed-UAV identities × five task modes × two obstacle rates × twenty matched trials.

## 6. Output locations

New runs write generated files under `logs/`, which is excluded from Git. The committed evidence in `results/` is frozen and should not be overwritten.

- `results/raw/`: final ledgers, event logs, summaries, and statistical tables.
- `results/perception/`: independent per-cell/class/summary evaluation tables for the five final AirSim cases.

The reader-facing workbook, `Final_Master_Project_Experiment_Results.xlsx`, is supplied separately with the project submission.

## 7. Automated verification

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The final package is expected to report `Ran 56 tests` followed by `OK`.
