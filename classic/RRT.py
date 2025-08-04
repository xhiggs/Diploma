from classic.utils.helpers import *

class RRT:
    N_MAX = 10000

    def __init__(self, maze, start, end, step=0.25):
        self.maze = maze
        self.width, self.height = maze.shape
        self.start = point(*start)
        self.end = point(*end)
        self.step_len = step

        self.tree_vertexes = np.array([self.start])
        
        self.start_id = point_id(self.start, self.tree_vertexes)
        self.end_id = None

        print('indices', self.start_id, self.end_id)

        self.parents = np.zeros(1, dtype=int)
        self.parents[self.start_id] = -1

    def __sample_point_uniform(self):
        return np.array([
            np.random.uniform(0, self.height), 
            np.random.uniform(0, self.width)
        ])
        

    def step(self):
        p_sampled = self.__sample_point_uniform()

        p_nearest_id = nearest_point_id(p_sampled, self.tree_vertexes)[0]
        p_nearest = self.tree_vertexes[p_nearest_id]
        p_new = p_nearest + self.step_len * (p_sampled - p_nearest) / dist(p_nearest, p_sampled)
        
        p_new[0] = min(max(0, p_new[0]), self.height - 1e-5)
        p_new[1] = min(max(0, p_new[1]), self.width - 1e-5)

        # print(self.width, self.height, p_new)

        if not is_point_accessible(p_new, self.maze):
            return False

        if not ray_casting(p_new, p_nearest, self.maze):
            return False
        
        self.tree_vertexes = np.concatenate([self.tree_vertexes, [p_new]])
        self.parents = np.concatenate([self.parents, [p_nearest_id]])

        if dist(p_new, self.end) < self.step_len:
            self.tree_vertexes = np.concatenate([self.tree_vertexes, [self.end]])
            self.end_id = self.tree_vertexes.shape[0] - 1
            self.parents = np.concatenate([self.parents, [p_nearest_id]])
            return True
        
        # print(self.tree_vertexes)

        return False

    def solve(self):
        step_count = 0

        while not self.step() and step_count < self.N_MAX:
            step_count += 1

            if step_count % 100 == 0:
                print('step_count =', step_count)

        print('END. step_count =', step_count, 'N_MAX =', self.N_MAX)
        
        if self.end_id is not None:
            path = [self.end_id]
            while path[-1] != self.start_id:
                path.append(self.parents[path[-1]])
            
            path = path[::-1]
            return np.array([self.tree_vertexes[i] for i in path])
        else:
            return None
