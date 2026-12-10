import cosysairsim as airsim


VEHICLES = ["Drone1", "Drone2", "Drone3"]
ALTITUDE = -5
VELOCITY = 3
CELL_SIZE = 2


def grid_to_airsim(row, col):
    x = row * CELL_SIZE
    y = col * CELL_SIZE
    z = ALTITUDE
    return x, y, z


def main():
    client = airsim.MultirotorClient()
    client.confirmConnection()

    available = client.listVehicles()
    print(f"Available vehicles: {available}")

    for vehicle in VEHICLES:
        if vehicle not in available:
            raise RuntimeError(f"{vehicle} was not found.")

    enabled = []

    try:
        for vehicle in VEHICLES:
            client.enableApiControl(True, vehicle_name=vehicle)
            client.armDisarm(True, vehicle_name=vehicle)
            enabled.append(vehicle)

        print("Taking off...")
        takeoffs = [
            client.takeoffAsync(vehicle_name=vehicle)
            for vehicle in VEHICLES
        ]

        for command in takeoffs:
            command.join()

        # One logical target for each drone.
        targets = {
            "Drone1": (1, 0),
            "Drone2": (1, 1),
            "Drone3": (1, 2),
        }

        print("Executing three-drone grid movement...")
        movements = []

        for vehicle, (row, col) in targets.items():
            x, y, z = grid_to_airsim(row, col)

            print(
                f"{vehicle}: grid ({row}, {col}) "
                f"→ AirSim ({x}, {y}, {z})"
            )

            movements.append(
                client.moveToPositionAsync(
                    x,
                    y,
                    z,
                    VELOCITY,
                    vehicle_name=vehicle
                )
            )

        for command in movements:
            command.join()

        print("All drones reached their targets.")

    finally:
        print("Landing...")
        landings = [
            client.landAsync(vehicle_name=vehicle)
            for vehicle in enabled
        ]

        for command in landings:
            command.join()

        for vehicle in enabled:
            client.armDisarm(False, vehicle_name=vehicle)
            client.enableApiControl(False, vehicle_name=vehicle)

        print("All drones landed and API control was released.")


if __name__ == "__main__":
    main()