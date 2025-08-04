import numpy as np
from numpy.random import randint as rndint
import torch

from dataset.maze import Maze2D


class MazeMapGenerator:
    def __init__(self, width, height, min_tile_path_len):
        self.width, self.height = width, height
        self.min_tile_path_len = min_tile_path_len
    
    def sample(self):
        for _ in range(8):
            maze = np.random.choice([0, 1], size=(self.height, self.width))

            for _ in range(16):
                start = (rndint(0, self.height - 1), rndint(0, self.width - 1))

                if maze[start[0], start[1]] == 1:
                    continue

                if np.max(Maze2D.bfs_enumerate(maze, start)) < self.min_tile_path_len:
                    continue

                return maze
        
        raise ValueError('Maze generation failed. Limit reached. Try again.')

class MazeStartEndGenerator:
    def __init__(self, maze_map, min_tile_path_len):
        self.maze_map = maze_map.copy()
        self.height, self.width = maze_map.shape
        self.min_tile_path_len = min_tile_path_len

    def sample(self, n_samples):
        start_end_coords = []

        while len(start_end_coords) < n_samples:
            start = (rndint(0, self.height - 1), rndint(0, self.width - 1))

            if self.maze_map[start[0], start[1]] == 1:
                continue

            maze_bfs_copy = Maze2D.bfs_enumerate(self.maze_map, start)

            # print(np.max(maze_bfs_copy))

            if np.max(maze_bfs_copy) < self.min_tile_path_len:
                continue

            most_distanced_end_coords = np.argwhere(maze_bfs_copy == np.max(maze_bfs_copy))
            end = most_distanced_end_coords[np.random.choice(most_distanced_end_coords.shape[0])]
            
            start_coords = (start[0] + 0.5, start[1] + 0.5)
            end_coords = (end[0] + 0.5, end[1] + 0.5)
            
            # print(maze_bfs_copy)

            start_end_coords.append(tuple([start_coords, end_coords]))
        
        # return torch.Tensor(np.array(start_end_coords)).T
        return start_end_coords

class MazeExstractor:
    def __init__(self, mazes):
        self.mazes = mazes
    
    def sample(self):
        return self.mazes