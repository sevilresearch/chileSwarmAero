"""Restore the normal mixed 15-row farm after the workload demo."""

from AirSimBridge.airsim_controller import AirSimController
from Environment.grid import Grid
from Experiments.crop_layout import export_crop_layout


FARM_ROWS = 15
STATIONS_PER_ROW = 12
FARM_SEED = 20260913


def main():
    grid = Grid(
        rows=FARM_ROWS,
        cols=STATIONS_PER_ROW,
        task_mode="mixed",
        obstacle_rate=0.0,
        seed=FARM_SEED,
    )
    controller = AirSimController(
        altitude=-3,
        velocity=2,
        row_spacing=2,
        column_spacing=5,
        scan_start_y=1.5,
    )
    layout_path = export_crop_layout(
        grid,
        controller,
        controller.crop_layout_path,
    )

    print("Standard mixed full-field layout restored.")
    print(f"Layout: {layout_path}")
    print(
        "Run build_presentation_farm.py inside Unreal Editor once more to "
        "restore the saved level before a normal full-field validation."
    )


if __name__ == "__main__":
    main()
