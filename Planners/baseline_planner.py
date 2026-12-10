import random

class BaselinePlanner:
    def __init__(self, grid, drones):
        self.grid = grid
        self.drones = drones

    def get_next_move(self, drone=None):
        unvisited = []

        for i in range(self.grid.rows):
            for j in range(self.grid.cols):
                if self.grid.is_valid_cell(i, j) and not self.grid.is_visited(i, j):
                    unvisited.append((i, j))

        if not unvisited:
            return None

        return random.choice(unvisited)
