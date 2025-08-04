from classic.dijkstra import Dijkstra
from classic.Astar import Astar
from classic.RRT import RRT
from classic.PRM import PRM
from dataset.maze import *
from classic.utils.helpers import *
from diffuser.training import train_diffusion_model, sample_diffusion
from utils.sampler import BatchPathSampler
from diffuser.helpers.unet import DiffusionUNet1D
from utils.smooth_path import PathSmoother
from dataset.maze_generation import MazeStartEndGenerator
from dataset.maze3x3 import MAZES_3x3_HARDCODED
from dataset.maze6x6 import MAZES_6x6_HARDCODED
from dataset.maze5x5 import MAZES_5x5_HARDCODED
from datetime import datetime
from utils.eval import eval

# MAZE_MAP = MAZES_3x3_HARDCODED[1] # 0.5|0.5, 2.5|0.5
# MAZE_MAP = MAZES_5x5_HARDCODED[0] # 0.5|1.5, 2.5|3.5
MAZE_MAP = MAZES_6x6_HARDCODED[0] # 0.5|0.5, 5.5|5.5

# MAZE = MAZE_SMALL_1
# MAZE = MAZE_LARGE_1
STEP = 0.1
ALGO = RRT
UNET = DiffusionUNet1D()

model = UNET
model.load_state_dict(torch.load("out/6x6_v0_best_mb1_lr0.001.pth"))
model.eval()

# now = datetime.now()
trajectory = sample_diffusion(model, (1, 2, 64), torch.Tensor([0.5, 0.5]).reshape(2, 1), torch.Tensor([5.5, 5.5]).reshape(2, 1))
# print((datetime.now() - now).total_seconds())
# print(eval(trajectory[0]))

show_maze(MAZE_MAP, trajectory[0])




# ps = PathSmoother(max_iter=15, lr=0.01)
# ALGO = ALGO.load_maze(MAZE_MAP, STEP)

# now = datetime.now()
# trajectory = torch.Tensor(ALGO(MAZE_MAP, (0.5, 1.5), (2.5, 3.5), STEP).solve()).T
# trajectory = ps.smooth(trajectory, Maze2D(MAZE_MAP, (0.5, 0.5), (2.5, 0.5)))
# print((datetime.now() - now).total_seconds())
# print(eval(trajectory))
# show_maze(MAZE_MAP, trajectory)

# show_maze(Maze2D(MAZE_MAP, (0.5, 0.5), (5.5, 5.5)))

# mseg = MazeStartEndGenerator(MAZE_MAP, 5)
# bps = BatchPathSampler(ALGO)
# trajectories = bps.sample(MAZE_MAP, STEP, mseg.sample(64), 48)

# model = train_diffusion_model("5x5_v0", UNET, MAZE_MAP, [trajectories], epochs=10000, lr=1e-3)

# for i in range(len(trajectories)):
#     print(trajectories[i].T[0].view(2, 1).shape)
#     test_res = sample_diffusion(model, (1, 2, 64), trajectories[i].T[0].view(2, 1), trajectories[i].T[-1].view(2, 1))
#     print(test_res.shape)
#     show_maze(MAZE_MAP, test_res[0])

# model = UNET
# UNET.load_state_dict(torch.load("out/5x5_v0_best_mb1_lr0.001.pth"))
# model.eval()

# start, end = torch.Tensor([0.5, 1.5]).reshape(2, 1), torch.Tensor([4.5, 4.5]).reshape(2, 1)

# ps = PathSmoother(max_iter=15, lr=0.01)


# trajectory = ALGO.load_maze(MAZE_MAP, STEP).solve((0.5, 1.5), (4.5, 4.5))

# trajectory = ps.smooth(trajectory, Maze2D(MAZE_MAP, start, end))
# show_maze(MAZE_MAP, trajectory)

# sample_diffusion(model, (1, 2, 64), start, end)
# show_maze(MAZE_MAP, sample_diffusion(model, (1, 2, 64), start, end)[0])

# start, end = torch.Tensor([0.5, 0.5]).reshape(2, 1), torch.Tensor([2.5, 2.5]).reshape(2, 1)
# show_maze(MAZE_MAP, sample_diffusion(model, (1, 2, 64), start, end)[0])

# for trajectory in trajectories:
#     print(trajectory.shape)
#     show_maze(MAZE, trajectory)

# print(MAZES_3x3_HARDCODED[1])
# mseg = MazeStartEndGenerator(MAZES_3x3_HARDCODED[1], 3);

# print(*mseg.sample(5), sep='\n')

# show_maze(MAZES_3x3_HARDCODED[7])

# mg = MazeGenerator(4, 4, 6)
# sample = mg.sample()

# # print('start:', sample.start) 

# if sample is not None:
#     show_maze(sample)
# else:
#     print('Sample not found')

# show_maze(MAZE)

# ps = PathSmoother(max_iter=15, lr=0.01)
# trajectory = ALGO.load(MAZE, STEP).solve()

# print(trajectory.shape)

# temp_maze = Maze2D(np.array([
#     [0, 0, 1, 1],
#     [0, 1, 0, 1],
#     [0, 0, 0, 0],
# ]), (0.5, 0.5), (2.5, 3.5))

# path = temp_maze.solve_discrete_path()

# show_maze(temp_maze, path)


# show_maze(MAZE, ps.smooth(trajectory, MAZE))
# show_maze(MAZE, trajectory)



# print(trajectory.shape)

# samplers = [PathSampler(MAZE, ALGO, STEP)]
# trajectory = train_diffusion_model(UNET(), MAZE, samplers, epochs=2000, lr=1e-3).squeeze(0)

# print(trajectory.shape)
# show_maze(MAZE, trajectory)

