class Drone:
    def __init__(self, drone_id, x, y):
        self.drone_id = drone_id
        self.x = x
        self.y = y
        self.start_position = (x, y)

        self.cells_visited = 0
        self.path = [(x, y)]
        self.visited_cells = []
        self.total_distance = 0
        self.energy = 0
        self.idle_time = 0
        self.action_time = 0.0
        self.is_frozen = False

        self.committed_lane = None
        self.sweep_direction = None
        self.helper_mode = False

        self.completed_tasks = {
            "inspection": 0,
            "watering": 0,
            "planting": 0,
        }

    def freeze(self):
        self.is_frozen = True

    def unfreeze(self):
        self.is_frozen = False

    def move_to(self, x, y, task_type=None, action_duration=0.0):
        # The repository measures movement in grid steps (Manhattan distance).
        distance = abs(self.x - x) + abs(self.y - y)
        self.total_distance += distance
        self.energy += distance * 0.5
        self.x = x
        self.y = y
        self.cells_visited += 1
        self.action_time += action_duration

        if self.path[-1] != (x, y):
            self.path.append((x, y))
        self.visited_cells.append((x, y, task_type))

        if task_type in self.completed_tasks:
            self.completed_tasks[task_type] += 1

