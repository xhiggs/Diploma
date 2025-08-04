import matplotlib.pyplot as plt
import numpy as np
import torch

class Maze2D:
    def __init__(self, maze, start, end, additive_dist=0.2):
        self.maze = maze
        self.height, self.width = maze.shape
        self.min_dist = 0.5 + additive_dist

        if start is not None and end is not None:
            self.start = torch.Tensor(start)
            self.end = torch.Tensor(end)

        self.obstacles_coords = None        
        self.obstacles_by_points = None
    
    def dist_to_obstacle(self, points):
        if self.obstacles_coords is None:
            obstacles_coords = []
            for _i in range(self.height):
                for _j in range(self.width):
                    if self.maze[_i, _j] == 1:
                        obstacles_coords.append((_i + 0.5, _j + 0.5))

            self.obstacles_coords = torch.Tensor(obstacles_coords).T

        if self.obstacles_by_points is None:
            self.obstacles_by_points = self.obstacles_coords \
                .reshape(1, self.obstacles_coords.shape[0], 1, self.obstacles_coords.shape[1]) \
                .repeat(points.shape[0], 1, points.shape[2], 1)
        
        return ((self.obstacles_by_points - points.unsqueeze(-1)).abs().sum(1))

    def is_points_in_obstacle(self, points):
        return (self.dist_to_obstacle(points) < self.min_dist).int().sum(-1)

    def count_points_in_obstacle(self, points):
        return self.is_points_in_obstacle(points).sum(-1).unsqueeze(1)


    def solve_discrete_path(self):
        start, end = Maze2D.to_indices(self.start.tolist()), Maze2D.to_indices(self.end.tolist())
        maze_copy = Maze2D.bfs_enumerate(self.maze, start, end)

        if not maze_copy[self.end[0], self.end[1]] == 0:
            return None
        
        return Maze2D.recover_path_by_bfs(maze_copy, start, end)

    @staticmethod
    def bfs_enumerate(maze, start, end=None):
        maze_copy = maze.copy()
        maze_copy[start[0], start[1]] = 2

        bfs, count = [start], 3

        while bfs:
            new_bfs = []

            for p in bfs:
                if end is not None and p[0] == end[0] and p[1] == end[1]:
                    return maze_copy

                for i, j in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    p_n = (p[0] + i, p[1] + j)
                    if p_n[0] >= 0 and p_n[1] >= 0 and p_n[0] < maze_copy.shape[0] and \
                            p_n[1] < maze_copy.shape[1] and maze_copy[p_n[0], p_n[1]] == 0:
                        maze_copy[p_n[0], p_n[1]] = count
                        new_bfs.append(p_n)

            bfs = new_bfs
            count += 1
        
        return maze_copy
    
    @staticmethod
    def recover_path_by_bfs(maze, start, end):
        path = [end]
        count = maze[end[0], end[1]] - 1
        
        while path[-1] != start:
            for i, j in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                p_n = (path[-1][0] + i, path[-1][1] + j)
                if p_n[0] >= 0 and p_n[1] >= 0 and p_n[0] < maze.shape[0] \
                        and p_n[1] < maze.shape[1] and maze[p_n[0], p_n[1]] == count:
                    path.append(p_n)
                    break

            count -= 1

            if count < 0:
                return None # TODO: add exception
        
        return torch.Tensor(np.array(path[::-1])).T + 0.5

    @staticmethod
    def to_indices(coords):
        return tuple([int(round(coord - 0.5)) for coord in coords])

    @staticmethod
    def to_coords(indices):
        return tuple([coord + 0.5 for coord in indices])




MAZE_SMALL_TEST_1 = Maze2D(np.array([
    [0, 1],
    [0, 0]
]), (0.5, 0.5), (1.5, 1.5))

MAZE_SMALL_TEST_2 = Maze2D(np.array([
    [0, 0, 1],
    [0, 1, 0],
    [0, 0, 0]
]), (0.5, 0.5), (2.5, 2.5))

MAZE_SMALL_TEST_3 = Maze2D(np.array([
    [0, 0, 0],
    [1, 1, 0],
    [0, 0, 0]
]), (0.5, 0.5), (2.5, 0.5))

MAZE_SMALL_1 = Maze2D(np.array([
    [0, 1, 0, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 0, 1, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0]
]), (0.5, 0.5), (4.5, 4.5))

MAZE_MEDIUM_1 = Maze2D(np.array([
    [0, 0, 1, 0, 1, 0, 0, 1, 0, 1],
    [0, 0, 1, 0, 0, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 1, 0, 0, 1],
    [0, 0, 0, 1, 0, 1, 1, 1, 0, 0],
    [0, 1, 1, 1, 0, 1, 0, 0, 0, 1],
    [0, 0, 0, 1, 0, 1, 0, 1, 1, 1],
    [0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 1, 0, 1, 1, 1],
    [0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
]), (0.5, 0.5), (9.5, 9.5))

MAZE_BIG_1 = Maze2D(np.array([
    [0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1],
    [1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0],
    [0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0],
    [0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0],
    [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0],
    [1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
]), (0.5, 0.5), (14.5, 14.5))

MAZE_LARGE_1 = Maze2D(np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
    [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1],
    [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0],
    [0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1],
    [0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1],
    [0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1],
    [1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1],
    [0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
]), (0.5, 0.5), (19.5, 19.5))

def show_maze_old(maze, trajectory = None):
    plt.figure(figsize=(5, 5))
    plt.imshow(maze, cmap='gray_r')  # gray_r: 0 - белый, 1 - чёрный

    height, width = maze.shape

    for i in range(width - 1):
        plt.plot([i + 0.5, i + 0.5], [-0.5, width - 0.5], 'gray', alpha=0.5)
    for i in range(height - 1):
        plt.plot([-0.5, height - 0.5], [i + 0.5, i + 0.5], 'gray', alpha=0.5)
    
    if trajectory is not None:
        y_coords, x_coords = trajectory[:, 0] - 0.5, trajectory[:, 1] - 0.5  # Разделяем на списки X и Y
        plt.plot(x_coords, y_coords, 'r-', linewidth=2)  # Красная линия
        plt.plot(x_coords, y_coords, 'ro')  # Красные точки

        # 5. Можно выделить старт и цель
        plt.plot(x_coords[0], y_coords[0], 'go', label='Start')   # зелёная точка — старт
        plt.plot(x_coords[-1], y_coords[-1], 'bo', label='Goal')  # синяя точка — цель

    plt.xticks([])  # Убираем подписи по оси X
    plt.yticks([])  # Убираем подписи по оси Y
    plt.title("Maze")
    plt.grid(False)

    if trajectory is not None:
        pass # -0.5
    
    plt.show()

def show_maze(maze_obj, trajectory = None):
    if isinstance(maze_obj, np.ndarray) and trajectory is not None:
        maze_obj = Maze2D(maze_obj, trajectory.T[0], trajectory.T[-1])

    plt.figure(figsize=(5, 5))
    plt.imshow(maze_obj.maze, cmap='gray_r')  # gray_r: 0 - белый, 1 - чёрный

    height, width = maze_obj.maze.shape

    for i in range(height - 1):
        plt.plot([-0.5, width - 0.5], [i + 0.5, i + 0.5],'gray', alpha=0.5)
    for i in range(width - 1):
        plt.plot([i + 0.5, i + 0.5], [-0.5, height - 0.5], 'gray', alpha=0.5)
    
    if trajectory is not None:
        y_coords, x_coords = trajectory[0, :] - 0.5, trajectory[1, :] - 0.5  # Разделяем на списки X и Y
        plt.plot(x_coords, y_coords, 'r-', linewidth=2)  # Красная линия
        plt.plot(x_coords, y_coords, 'ro')  # Красные точки

    # 5. Можно выделить старт и цель
    plt.plot(maze_obj.start[1] - 0.5, maze_obj.start[0] - 0.5, 'go', label='Start')   # зелёная точка — старт
    plt.plot(maze_obj.end[1] - 0.5, maze_obj.end[0] - 0.5, 'bo', label='Goal')  # синяя точка — цель

    plt.xticks([])  # Убираем подписи по оси X
    plt.yticks([])  # Убираем подписи по оси Y
    plt.title("Maze")
    plt.grid(False)
    plt.show()

