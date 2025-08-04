from classic.utils.helpers import *
import numpy as np
from heapq import heappush, heappop

class Dijkstra:
    def __init__(self, maze, start, end, step=0.25):
        self.maze = maze
        self.width, self.height = maze.shape
        self.start = point(*start)
        self.end = point(*end)
        self.step_len = step

        self.vertexes = generate_vertexes(self.width, self.height, step=step)
        
        if not has_point(self.start, self.vertexes):
            self.vertexes = np.concatenate([self.vertexes, [self.start]])
        if not has_point(self.end, self.vertexes):
            self.vertexes = np.concatenate([self.vertexes, [self.end]])
        
        # print(self.vertexes, has_point(self.start, self.vertexes))
        
        self.start_id = point_id(self.start, self.vertexes)
        self.end_id = point_id(self.end, self.vertexes)

        print('indices', self.start_id, self.end_id)

        self.cost = np.zeros(self.vertexes.shape[0], dtype=float)
        self.parents = np.zeros(self.vertexes.shape[0], dtype=int)
        self.parents[self.start_id] = -1

        self.open_list, self.closed_list = list(), set()
        heappush(self.open_list, (0, self.start_id))
    
    def step(self):
        # print(list(self.open_list))
        # print(list(self.closed_list))
        # print('---')

        o_vertex = heappop(self.open_list)[1]

        print(dist(self.vertexes[o_vertex], self.end))

        if o_vertex == self.end_id:
            # self.parents[self.end_id] = o_vertex
            return True

        for n_vertex in self.__neighbours(o_vertex):
            self.closed_list.add(o_vertex)
            
            if not is_point_accessible(self.vertexes[n_vertex], self.maze):
                self.parents[n_vertex] = -2
                continue

            if n_vertex not in self.closed_list and not any([n_vertex == o[1] for o in self.open_list]):                    
                self.parents[n_vertex] = o_vertex
                self.cost[n_vertex] = self.cost[o_vertex] + dist(self.vertexes[o_vertex], self.vertexes[n_vertex])

                heappush(self.open_list, (self.cost[n_vertex], n_vertex))
            
        # print(list(self.open_list))
        # print(list(self.closed_list))
        # print('---')

        return False

    def solve(self):
        step_count = 0

        print(self.closed_list)

        while not self.step() and len(self.open_list) > 0:
            step_count += 1

        print('step_count =', step_count, '\tcost =', self.cost[self.end_id])
        
        path = [self.end_id]
        while path[-1] != self.start_id:
            path.append(self.parents[path[-1]])
        
        path = path[::-1]
        return np.array([self.vertexes[i] for i in path])

    def __neighbours(self, vertex_id, dist=0.4):
        # return points_in_area_id(self.vertexes[vertex_id], self.vertexes, dist)
        return points_in_area_id(self.vertexes[vertex_id], self.vertexes, self.step_len * 1.1)