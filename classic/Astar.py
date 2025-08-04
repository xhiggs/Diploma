from classic.utils.helpers import *
from heapq import heappush, heappop
import torch
import numpy as np

class Astar:
    def __init__(self):
        self.maze = None
        self.width, self.height = None, None
        self.start = None
        self.end = None
        self.step_len = None
        self.vertexes = None
        self.start_id, self.end_id = None, None
        self.cost = None
        self.parents = None
        self.open_list, self.closed_list = None, None
    
    def __step(self):
        o_vertex = heappop(self.open_list)[1]

        if o_vertex == self.end_id:
            return True

        for n_vertex in self.__neighbours(o_vertex):
            self.closed_list.add(o_vertex)
            
            if not is_point_accessible(self.vertexes[n_vertex], self.maze):
                self.parents[n_vertex] = -2
                continue

            if n_vertex not in self.closed_list and not any([n_vertex == o[1] for o in self.open_list]):                    
                self.parents[n_vertex] = o_vertex
                self.cost[n_vertex] = self.cost[o_vertex] + dist(self.vertexes[o_vertex], self.vertexes[n_vertex]) \
                    + dist(self.vertexes[n_vertex], self.vertexes[self.end_id])

                heappush(self.open_list, (self.cost[n_vertex], n_vertex))

        return False

    def solve(self, start, end):
        self.clear_start_end_states()
        self.load_start_end(start, end)

        if self.maze is None:
            raise Exception('Astar is not initialized with a sample of maze. Call load() first.')

        step_count = 0

        while not self.__step() and len(self.open_list) > 0:
            step_count += 1
        
        path = [self.end_id]
        while path[-1] != self.start_id:
            path.append(self.parents[path[-1]])

        path = path[::-1]
        return torch.Tensor(np.array([self.vertexes[i] for i in path])).T

    def __neighbours(self, vertex_id, dist=0.4):
        return points_in_area_id(self.vertexes[vertex_id], self.vertexes, self.step_len * 1.1)
    
    def load_start_end(self, start, end):
        self.start = point(*start)
        self.end = point(*end)

        self.vertexes = generate_vertexes(self.width, self.height, step=self.step_len)

        if not has_point(self.start, self.vertexes):
            self.vertexes = np.concatenate([self.vertexes, [self.start]])
        if not has_point(self.end, self.vertexes):
            self.vertexes = np.concatenate([self.vertexes, [self.end]])
        
        self.start_id = point_id(self.start, self.vertexes)
        self.end_id = point_id(self.end, self.vertexes)

        self.cost = np.zeros(self.vertexes.shape[0], dtype=float)
        self.parents = np.zeros(self.vertexes.shape[0], dtype=int)
        self.parents[self.start_id] = -1

        self.open_list, self.closed_list = list(), set()
        heappush(self.open_list, (0, self.start_id))
    
    def clear_start_end_states(self):
        self.start, self.end = None, None
        self.vertexes = None
        self.start_id, self.end_id = None, None

        self.cost, self.parents = None, None
        self.open_list, self.closed_list = None, None

    def load_maze(self, maze_map, step):
        self.maze = maze_map
        self.width, self.height = self.maze.shape
        self.step_len = step

        return self