from Environment.grid import Grid
from Environment.drone import Drone

from Planners.pcp_planner import PCPPlanner
from Planners.lp_planner import LPPlanner
from Planners.baseline_planner import BaselinePlanner

from Experiments.run_experiments import run_simulation, save_results

from AirSimBridge.airsim_controller import AirSimController
from AirSimBridge.export_airsim_mission import AirSimMissionExporter


USE_AIRSIM = False
EXPORT_AIRSIM_MISSION = True
MISSION_EXPORT_PLANNER = LPPlanner


def create_environment():
    grid = Grid(20, 20, task_mode="mixed", obstacle_rate=0.15)

    drones = [
        Drone(0, 0, 0),
        Drone(1, 0, 1),
        Drone(2, 0, 2)
    ]

    return grid, drones


def run_planner(planner_class, export_mission=False):
    grid, drones = create_environment()
    planner = planner_class(grid, drones)

    airsim_controller = None

    if USE_AIRSIM:
        airsim_controller = AirSimController(altitude=-10, velocity=5)

    results = run_simulation(
        grid,
        drones,
        planner,
        airsim_controller=airsim_controller,
        use_airsim=USE_AIRSIM
    )

    if export_mission:
        exporter = AirSimMissionExporter(scale=5.0, altitude=-10)
        exporter.export(drones)

    return results


def main():
    planner_classes = [
        PCPPlanner,
        LPPlanner,
        BaselinePlanner
    ]

    all_results = []

    for planner_class in planner_classes:
        export_mission = (
            EXPORT_AIRSIM_MISSION and
            planner_class == MISSION_EXPORT_PLANNER
        )

        result = run_planner(
            planner_class,
            export_mission=export_mission
        )

        all_results.append(result)

    save_results(all_results)

    print("\n===== FINAL COMPARISON RESULTS =====")
    for result in all_results:
        print(result)


if __name__ == "__main__":
    main()