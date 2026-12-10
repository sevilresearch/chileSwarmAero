# Final Experimental Evidence

These CSVs are the frozen evidence snapshot supporting the MS project report. New experiment runs write to `logs/`. Use the mission IDs in the repository README and `raw/final_project_experiment_status.csv` to identify the runs cited in the report. The historical ledgers also retain development runs.

## Reader-facing workbook

The companion workbook, `Final_Master_Project_Experiment_Results.xlsx`, summarizes the full-field, controlled workload, randomized failure, perception, AirSim, statistical, and final-status records. Its summary formulas use the November 17 workload missions.

## Raw evidence

`raw/` includes:

- Final AirSim and experiment-status ledgers.
- Full-field and normalized controlled-workload validation records.
- PCP and LP controlled-workload service event logs.
- The 3,600-run failure-timing dataset and statistical summaries.
- Deployment, motion, and primary matched-comparison tables.

## Perception evidence

`perception/` contains the independent evaluation tables for the two full-field missions and the early, middle, and late failure-recovery missions. Together these cases contain 576 evaluated crop images.

The cell-level tables preserve the image paths, expected labels, predictions, visual confidence scores, texture features, and correctness indicators. The source images are supplied separately as companion evidence. To reproduce a file-based image audit, place them under `logs/crop_scans/<mission_id>/` with their original filenames.
