from itertools import product
import numpy as np

def point(x, y):
    return np.array([x, y])

def generate_vertexes(width, height, step=0.25):
    return np.array(list(product(np.arange(step, width, step), np.arange(step, height, step))))

def distq(point1, point2):
    # print(point1, point2)
    if point1.shape != point2.shape:
        return ((point1 - point2) ** 2).sum(axis=1)
    else:
        return ((point1 - point2) ** 2).sum()

def dist(point1, point2):
    return np.sqrt(distq(point1, point2))

def points_in_area_id(point, points, radius):
    return np.where(distq(point, points) < radius ** 2)[0]
    # return [distq(point1, points2).argmin() for point1 in points1]

def nearest_point_id(point, points):
    # np.where((points == point).all(axis=1))[0].size != 0
    return np.where((points[distq(point, points).argmin()] == points).all(axis=1))[0]

def nearest_point(point, points):
    return points[nearest_point_id(point, points)]


def is_point_accessible(point, maze, step=0.15):
    # print(point, int(round(point[0] - 0.5)), int(round(point[1] - 0.5)))
    # return maze[int(round(point[0] - 0.5)), int(round(point[1] - 0.5))] == 0

    accessible = True
    for i in [-1, 1]:
        for j in [-1, 1]:
            try:
                accessible = accessible and maze[int(round(point[0] - 0.5 + i * step)), int(round(point[1] - 0.5 + j * step))] == 0
            except IndexError:
                pass
    return accessible

def has_point(point, points):
    # print(point)
    # print('f', np.where((points == point).all(axis=0)))
    return np.where((points == point).all(axis=1))[0].size != 0
#          np.where((maze == np.array([0.5, 0.5])).all(axis=1))

def point_id(point, points):
    pts = np.where((points == point).all(axis=1))[0]
    # print(point, pts)
    return None if pts.size == 0 else pts[0]

def ray_casting(point1, point2, maze, step=0.01):
    n_points = int(dist(point1, point2) / step) + 1

    if n_points != 0:
        for n_i in range(n_points + 1):
            point = point1 + (point2 - point1) * (n_i / n_points)
            if not is_point_accessible(point, maze):
                return False
    return True