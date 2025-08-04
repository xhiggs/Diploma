import numpy as np
import torch


class PathSmoother:
    def __init__(self, lr=0.01, max_iter=15, h=1e-5):
        self.lr = lr
        self.max_iter = max_iter
        self.h = h

    def __cost_function(self, left, current, right, path, maze): # Add ray tracing and mean dist
        x1, y1 = left
        xb, yb = current
        x2, y2 = right

        numerator = abs((y2 - y1) * xb - (x2 - x1) * yb + x2 * y1 - y2 * x1)
        denumerator = np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
        straightening_cost = (numerator / denumerator)

        # print("HEY", PathSmoother._get_points_mean_dist(path), left, current, right)

        mean_dist_between_points_cost = abs(
            PathSmoother._get_points_mean_dist(path) - \
                abs(left - current).sum() / 2. - abs(current - right).sum() / 2.
        )

        # print('HEYEEEEEE', current.reshape(1, 2, -1))

        dist_to_obstacles = maze.dist_to_obstacle(current.reshape(1, 2, -1))
        dist_to_obstacle_cost = (1. / (dist_to_obstacles + 1e-4)).mean().item() + np.exp(1. - dist_to_obstacles).mean().item()

        path_len_cost = PathSmoother._get_points_mean_dist(path)

        return straightening_cost + mean_dist_between_points_cost + dist_to_obstacle_cost + path_len_cost

    def __get_grad(self, left, current, right, path, maze):
        x, y = current

        # print("WTF", left, current, right, x, y)
        # print(torch.stack([x, y], dim=0))

        g = lambda x_, y_: self.__cost_function(left, torch.stack([x_, y_], dim=0), right, path, maze)

        df_dx = (g(x + self.h, y) - g(x - self.h, y)) / (2 * self.h)
        df_dy = (g(x, y + self.h) - g(x, y - self.h)) / (2 * self.h)

        return (df_dx, df_dy)

    def smooth(self, path, maze):
        # print('path_shape: ', path.shape)

        path = list(torch.unbind(path.T, dim=0))

        for _ in range(self.max_iter):
            # print(path[0])
            new_path = [path[0].clone()]

            for i in range(1, len(path) - 1):
                left, current, right = path[i - 1], path[i], path[i + 1]
                grad_x, grad_y = self.__get_grad(left, current, right, path, maze)

                new_path.append(
                    torch.Tensor([current[0] - self.lr * grad_x, current[1] - self.lr * grad_y])
                )
            
            new_path.append(path[-1].clone())
            path = new_path

        # print(new_path)
        return torch.stack(new_path, dim=0).T
    
    @staticmethod
    def _get_points_mean_dist(points):
        # print(points)
        points = torch.stack(points, dim=0).T
        left_shifted = points.clone().roll(-1)

        return ((points[:, :-1] - left_shifted[:, :-1]) ** 2).sum(0).sqrt().mean().item()
    