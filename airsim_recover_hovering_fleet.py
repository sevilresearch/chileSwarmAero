from AirSimBridge.airsim_controller import AirSimController
from Environment.drone import Drone


def main():
    drones = [
        Drone(drone_id=0, x=0, y=0),
        Drone(drone_id=1, x=1, y=0),
        Drone(drone_id=2, x=2, y=0),
    ]
    controller = AirSimController(
        altitude=-5,
        velocity=2,
        row_spacing=2,
        column_spacing=5,
        scan_start_y=1.5,
    )

    controller.connect()
    print("Taking control of the hovering fleet for safe recovery...")
    for drone in drones:
        vehicle_name = controller.get_vehicle_name(drone.drone_id)
        controller.client.enableApiControl(True, vehicle_name=vehicle_name)
        controller.client.armDisarm(True, vehicle_name=vehicle_name)

    controller._initialize_telemetry(drones)
    if not controller.close(drones):
        raise RuntimeError(
            "Fleet recovery stopped because a launch-pad position could not "
            "be verified. Leave Unreal in Play mode and inspect the warning."
        )

    print("HOVERING FLEET RECOVERY: PASS")


if __name__ == "__main__":
    main()
