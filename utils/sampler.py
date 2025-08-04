from utils.smooth_path import PathSmoother
from dataset.maze import Maze2D

import torch
import numpy as np


class BatchPathSampler:
    def __init__(self, algo):
        self.algo = algo
    
    def sample(self, maze_map, maze_step, start_end_tuples, upsample_to_len):
        self.algo.load_maze(maze_map, maze_step)

        trajectories = []
        for start, end in start_end_tuples:
            trajectory = self.algo.solve(start, end)
            trajectory = PathSmoother(lr=0.01, max_iter=10).smooth(trajectory, Maze2D(maze_map, start, end))
            trajectories.append(trajectory)
        
        upsample_to_len = max(upsample_to_len, (max(
            [trajectory.shape[1] for trajectory in trajectories]
        ) // 4 + 1) * 4)

        print("FINAL UPSAMPLE LEN: ", upsample_to_len)

        if upsample_to_len is not None:
            for i in range(len(trajectories)):
                trajectories[i] = self.__trajectory_upsampling(trajectories[i], upsample_to_len)

        for i in start_end_tuples:
            print("se: ", i)

        return torch.stack(trajectories)

    def __trajectory_upsampling(self, trajectory, to_len):
        traj_copy = list(torch.unbind(trajectory.T, dim=0))

        def count_dist(t):
            return [
            (t[i][0] - t[i + 1][0]) ** 2 + (t[i][1] - t[i + 1][1]) ** 2 
            for i in range(len(trajectory) - 1)
        ]

        points_dist = count_dist(traj_copy)
        
        while len(traj_copy) < to_len:
            max_ind = points_dist.index(max(points_dist))

            new_point = torch.Tensor([
                (traj_copy[max_ind][0] + traj_copy[max_ind + 1][0]) / 2,
                (traj_copy[max_ind][1] + traj_copy[max_ind + 1][1]) / 2
            ])

            traj_copy.insert(max_ind + 1, new_point)

            points_dist = count_dist(traj_copy)

        return torch.stack(traj_copy, dim=0).T
    
    