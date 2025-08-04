def eval(trajectory):
    return points_dist(trajectory), points_mean_angle(trajectory)

def points_dist(points):
    left_shifted = points.clone().roll(-1)
    return ((points[:, :-1] - left_shifted[:, :-1]) ** 2).sum(0).sqrt().sum()

def points_mean_angle(points):
    ps = points.T.tolist()

    cum_angle = 0

    for i in range(len(ps) - 2):
        A, B, C = ps[i], ps[i + 1], ps[i + 2]
        cum_angle += abs(angle_at_vertex(A, B, C, degrees=True))
    
    return cum_angle / (len(ps) - 2)


import numpy as np
import math

def angle_at_vertex(A, B, C, degrees=True):
    AB = np.array(B) - np.array(A)
    AC = np.array(C) - np.array(A)

    dot = np.dot(AB, AC)
    norm_AB = np.linalg.norm(AB)
    norm_AC = np.linalg.norm(AC)

    cos_theta = dot / (norm_AB * norm_AC)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    angle_rad = math.acos(cos_theta)
    return math.degrees(angle_rad) if degrees else angle_rad
    