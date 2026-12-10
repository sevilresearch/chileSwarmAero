"""Preview the 15-row crop-station layout without flying the drones."""

from AirSimBridge.airsim_controller import AirSimController
from Environment.grid import Grid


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
        altitude=-5,
        row_spacing=2,
        column_spacing=5,
        scan_start_y=1.5,
        presentation_mode=True,
        hide_screen_messages=True,
        spawn_presentation_crops=False,
        require_saved_scan_points=True,
    )

    print("Starting 15-row crop-layout preview; the drones will not fly.")
    if not controller.connect():
        raise RuntimeError("No configured AirSim drones were found.")

    controller.prepare_presentation(grid, drones=[])
    print(
        "Crop preview is ready in Unreal: 15 rows, 12 stations per row, "
        "and one centered crop model at every station."
    )


if __name__ == "__main__":
    main()
