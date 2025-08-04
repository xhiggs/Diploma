from classic.utils.helpers import *

class PRM():
    N_POINT_SAMPLES_PER_ITER = 1000
    MAX_ITER = 100

    def __init__(self, maze, start, end, step=0.25):
        self.maze = maze
        self.width, self.height = maze.shape
        self.start = point(*start)
        self.end = point(*end)
        self.step_len = step

        self.graph = {0: set({}), 1: set({})}
        self.graph_vertexes = np.array([self.start, self.end])
        
        self.start_id = 0
        self.end_id = 1

        print('indices', self.start_id, self.end_id)

    def __sample_point_uniform(self):
        return np.array([
            np.random.uniform(0, self.height), 
            np.random.uniform(0, self.width)
        ])

    def step(self):
        for _ in range(self.N_POINT_SAMPLES_PER_ITER):
            p_new = self.__sample_point_uniform()

            if not is_point_accessible(p_new, self.maze):
                continue

            self.graph_vertexes = np.concatenate([self.graph_vertexes, [p_new]])
            p_new_id = self.graph_vertexes.shape[0] - 1
            self.graph[p_new_id] = set()

            ps_nearest_ids = points_in_area_id(p_new, self.graph_vertexes, self.step_len)
            for p_nearest_id in ps_nearest_ids:
                if ray_casting(p_new, self.graph_vertexes[p_nearest_id], self.maze):
                    self.graph[p_nearest_id].add(p_new_id)
                    self.graph[p_new_id].add(p_nearest_id)
        
        print(self.graph_vertexes)

        return self.__check_if_solved()

    
    def __check_if_solved(self):
        viewed = set([self.start_id])
        current_path = [self.start_id]

        while current_path:
            if current_path[-1] == self.end_id:
                return current_path

            added_new = False

            for p_i in self.graph[current_path[-1]]:
                if p_i not in viewed:
                    current_path.append(p_i)
                    viewed.add(p_i)
                    added_new = True
                    break

            if not added_new:
                current_path.pop()

        return None
    
    def __get_path(self):
        viewed = set([self.start_id])
        current_path = [self.start_id]
        shortest_path = None

        while current_path:
            if current_path[-1] == self.end_id:
                if shortest_path is None or len(current_path) < len(shortest_path):
                    shortest_path = current_path[:]
                current_path.pop()
                continue

            added_new = False

            for p_i in self.graph[current_path[-1]]:
                if p_i not in viewed:
                    current_path.append(p_i)
                    viewed.add(p_i)
                    added_new = True
                    break

            if not added_new:
                current_path.pop()

        return shortest_path
        

    def solve(self):
        step_count = self.MAX_ITER
        path = None

        for i in range(self.MAX_ITER):
            if i % 100 == 0:
                print('step_count =', step_count)
            
            path = self.step()
            if path is not None:
                step_count = i + 1
                break


        print('END. step_count =', step_count, 'N_MAX =', self.MAX_ITER)
        
        path = self.__get_path()
        path = np.array([self.graph_vertexes[i] for i in path])

        return path
