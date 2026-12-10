# chileSwarmAero

This repository contains the Implementation and Analysis of Multi UAV Coverage Planning for Agricultural Monitoring in Simulation Environment. It compares the Preassigned Column Planner (PCP) with the adaptive Local Planner (LP) in a simulated agricultural field using three UAVs, downward-camera perception, unequal activity durations, helper behavior, and failure recovery.

![Three downward-camera panels above the simulated farm showing inspection, planting, and watering](docs/images/live-classification-example.png)

*Live AirSim crop classification showing each UAV's downward camera view and recommended task.*

## Main contributions

- Three-UAV coverage of a 15 × 12 field containing 180 crop waypoints.
- PCP fixed row ownership and LP dynamic row/task allocation.
- Camera-driven classification of green seedlings, yellow stressed crops, and red mature crops.
- Independent inspection, watering, and planting service durations.
- LP task claiming and helper behavior after a UAV finishes its assigned work.
- Early, middle, and late single-UAV failure validation.
- Repeated randomized experiments, paired statistical comparisons, motion sensitivity analysis, and deployment-strategy comparisons.

## Final validated results

| Validation | PCP | LP |
|---|---:|---:|
| 15 × 12 full-field coverage | 100% | 100% |
| Full-field scans | 180 | 180 |
| AirSim collisions / revisits | 0 / 0 | 0 / 0 |
| Controlled-workload service makespan | 400 s | 300 s |
| Controlled-workload post-finish idle time | 480 s | 180 s |
| Helper crop completions | 0 | 4 |

In the controlled 6 × 4 workload case, LP reduced service makespan by 25.0% and modeled post-finish idle time by 62.5%. Service makespan is the largest cumulative task dwell for any one UAV. It excludes flight, alignment, image handling, and waiting between dwells. The five perception audits evaluated 576 images from 180 distinct station coordinates. The recommendations matched the synthetic layout labels for all audited images.

The supporting CSVs are in [`results/`](results/). 

## Repository structure

```text
AirSimBridge/       AirSim connection, movement, camera capture, and visualization
Environment/        Grid and UAV state models
Experiments/        Experiment runners, analysis, and result writers
Perception/         Downward-camera crop analysis and live preview
Planners/           Baseline, PCP, LP, and workload-balancing LP planners
Visualization/      Result plotting utilities
tests/              Automated regression tests
unreal_farm/        Unreal farm level, materials, crop builder, and both layouts
config/             Reproducible Cosys-AirSim settings template
results/            Experiment summaries, event CSVs, and perception audits
docs/               Experiment reproduction instructions
```

## Software requirements

- Python 3.12 (validated with Python 3.12.3)
- Unreal Engine 5.5
- Blocks editor project and [Cosys-AirSim v3.3 for Unreal Engine 5.5](https://github.com/Cosys-Lab/Cosys-AirSim/releases/tag/5.5-v3.3)
- macOS, Linux, or Windows capable of running the selected Unreal environment

The recorded final implementation used an Apple M3 Pro MacBook Pro with 16 GB memory. Live validation uses a local Blocks editor project with the Cosys-AirSim plugin.

## Python setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e /path/to/Cosys-AirSim/PythonClient
```

Start in the root of the cloned repository or extracted source folder. On Windows, activate the environment with `.venv\Scripts\activate`.

Save a copy of [`config/airsim_settings.example.json`](config/airsim_settings.example.json) as `settings.json` in your Documents folder under `AirSim`. The template configures the three vehicles and their starting positions. [Cosys-AirSim settings locations](https://cosys-lab.github.io/Cosys-AirSim/settings/#where-are-settings-stored)

## Preparing the Unreal farm

1. Set up the editable Blocks project from [Cosys-AirSim v3.3 for Unreal Engine 5.5](https://github.com/Cosys-Lab/Cosys-AirSim/releases/tag/5.5-v3.3). Use `~/Cosys-AirSim/Unreal/Environments/Blocks` to match the validation scripts' default project path.
2. Copy the included [`unreal_farm/Content/MasterFarm/`](unreal_farm/Content/MasterFarm/) folder into `Blocks/Content/`. It contains the saved farm level and its two materials.
3. Download the FBX for [Free Pack - Stylized Tomato by PolyOne Studio](https://www.fab.com/listings/24d53823-a668-4181-8d5d-302a1279d947). Import the three growth stages into `Blocks/Content/Fab/Stylized_Tomato_Stages/` using the exact names and settings in the [Unreal farm setup guide](unreal_farm/README.md).

The farm must be rebuilt when switching between the mixed full-field/failure layout and the task-structured workload layout.

### Standard 15 × 12 mixed field

```bash
python prepare_standard_full_field_layout.py
```

### Unequal-workload visualization field

```bash
python prepare_workload_demo_layout.py
```

After running either command:

1. Copy `logs/presentation_crop_layout.csv` and `unreal_farm/build_presentation_farm.py` into the Unreal project's `Content/Python` directory.
2. Keep the CSV name as `presentation_crop_layout.csv` beside the builder.
3. Open `Content/MasterFarm/FarmEnvironment` and run `build_presentation_farm.py` in the Unreal Editor before starting Play. The [setup guide](unreal_farm/README.md#3-select-a-layout-and-build-the-crop-stations) shows the editor command.
4. Wait for `PRESENTATION FARM COMPLETE`, save the level, and then press Play.

Pre-generated copies of both layouts are also provided in [`unreal_farm/layouts/`](unreal_farm/layouts/). See [`unreal_farm/README.md`](unreal_farm/README.md) for the switching procedure.

The AirSim full-field and failure runners expect the layout CSV in the Blocks project's `Content/Python` directory under `~/Cosys-AirSim/Unreal/Environments/Blocks`. If Blocks is installed elsewhere, set `UNREAL_GROUND_TRUTH` to your layout CSV in the two full-field runners and `airsim_midmission_failure_validation.py`.

## Running the final AirSim validations

Run one command at a time from the repository root while `FarmEnvironment` is playing in Unreal Editor. Stop and restart Play between missions. Use the mixed layout for full-field and failure validation and the task-structured layout for the workload demonstrations.

```bash
# PCP and LP 15 × 12 full-field missions (1/3/5 s service durations)
python airsim_pcp_full_field_validation.py
python airsim_full_field_validation.py

# Controlled PCP and LP workload demonstrations (10/30/50 s durations)
python airsim_pcp_workload_validation.py
python airsim_lp_workload_validation.py

# LP recovery after early, middle, and late failures
python airsim_early_failure_validation.py
python airsim_midmission_failure_validation.py --timing middle
python airsim_late_failure_validation.py
```

The controlled workload validation uses six active rows and four stations per row. The 15 × 12 task-structured visual layout is used so the simulation retains the same presentation field while only the controlled subset is visited.

## Offline experiments and automated tests

```bash
# 3,600 matched early/middle/late failure runs
python -m Experiments.failure_timing_experiments --trials 20
python -m Experiments.failure_timing_analysis

# Other report experiments
python -m Experiments.paper_experiments
python -m Experiments.deployment_experiments
python -m Experiments.motion_experiments
python -m Experiments.statistical_analysis

# Regression suite
python -m unittest discover -s tests -p 'test_*.py' -v
```

The packaged final version contains 56 passing automated tests. More details about experiment configurations and output files are available in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Final evidence identifiers

- PCP full field: `20261110_104951`
- LP full field: `20261110_120839`
- PCP controlled workload: `20261117_191043`
- LP controlled workload/helper behavior: `20261117_192346`
- LP early failure: `20260926_212333`
- LP middle failure: `20261005_044914`
- LP late failure: `20261005_051407`

## Citation and use

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). This project uses the Sevil Research repository’s MIT license. See [`LICENSE`](LICENSE) for the full terms.
