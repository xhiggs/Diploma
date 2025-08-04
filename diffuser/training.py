import torch
from diffuser.helpers.loss import DiffusionLoss, DiffusionLossInput
from dataset.maze import Maze2D

from datetime import datetime as datatime
from matplotlib import pyplot as plt

from dataset.maze import show_maze
from dataset.maze5x5 import MAZES_5x5_HARDCODED

def train_diffusion_model(file_name, model, maze_map, macro_batches: list, epochs=100, lr=1e-4):
    simple_maze = Maze2D(maze_map, None, None)

    for i, batch_paths in enumerate(macro_batches):
        train_one_macro_batch(file_name, i + 1, model, simple_maze, batch_paths, epochs=epochs, lr=lr)

    return model

def train_one_macro_batch(file_name, macro_batch_i, model, maze_object, x_0, epochs=100, lr=1e-4):
    fname = f"out/{file_name}_best_mb{macro_batch_i}_lr{lr}"

    batch_size, channels, sample_size = x_0.shape

    # TODO: x_0 = x_0.to(device)
    diffusion_loss = DiffusionLoss()

    least_loss = None
    loss_per_epoch = []
    last_time_graph_update = datatime.now()

    for epoch_i in range(epochs):
        t = torch.randint(0, 1000, (batch_size,))
        betas = torch.linspace(1e-4, 0.02, 1000) # TODO: change schedule

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        dli_info = DiffusionLossInput(model, x_0, t, betas, maze_object.count_points_in_obstacle, obstacle_weight=10.)
        # print("FUCK", x_0.shape)
        loss = diffusion_loss(dli_info)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch_i % 100 == 0:
            print('epoch_i =', epoch_i)
            print("Loss:", loss.item())
        
        loss_per_epoch.append(loss.item())
        if least_loss is None:
            least_loss = loss.item()
        
        if (datatime.now() - last_time_graph_update).seconds > 5:
            last_time_graph_update = datatime.now()
            save_loss_graph(f"{fname}.png", loss_per_epoch)

        if loss.item() < least_loss:
            least_loss = loss.item()
            torch.save(model.state_dict(), f"{fname}.pth")

def save_loss_graph(file_name, loss_per_epoch):
    plt.plot(list(range(len(loss_per_epoch))), loss_per_epoch)
    plt.grid()
    plt.savefig(file_name)
    plt.close()

    # Reverse sampling with fixed start and goal
    # with torch.no_grad():
    #     # TODO: add .to(device)
    #     start = torch.tensor([[0.0, 0.0]] * batch_size).T.unsqueeze(0).squeeze(-1)  # shape (B, C, 1)
    #     goal = torch.tensor([[1.0, 1.0]] * batch_size).T.unsqueeze(0).squeeze(-1)   # shape (B, C, 1)
    #     sample = sample_diffusion(model, shape=(batch_size, channels, sample_size), betas=betas, device=x.device, start=start, goal=goal)
    #     print("Sample shape:", sample.shape)

# === Reverse sampling loop with fixed start and goal ===
def sample_diffusion(model, shape, start, goal):
    batch_size, chanells, sample_size = shape 
    betas = torch.linspace(1e-4, 0.02, sample_size)

    x = torch.randn(shape)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    for i, t in enumerate(reversed(range(len(betas)))):
        # if i in [0, 31, 63]:
        #     print(i)
        #     show_maze(MAZES_5x5_HARDCODED[0], x[0])


        # print(i)
        t_batch = torch.full((batch_size,), t, dtype=torch.long)
        # beta_t = betas[t]
        # alpha_t = alphas[t]
        alpha_bar_t = alpha_bars[t]
        alpha_bar_prev = alpha_bars[t - 1] if t > 0 else torch.tensor(1.0)

        with torch.no_grad():
            # print(x.shape, t_batch.shape)
            # return
            eps_theta = model(x, t_batch)

        x_0_pred = (x - (1 - alpha_bar_t).sqrt() * eps_theta) / alpha_bar_t.sqrt()

        # === Жесткое задание граничных условий ===
        x_0_pred[:, :, 0] = start.T.squeeze()
        x_0_pred[:, :, -1] = goal.T.squeeze()

        # === Soft-conditioning ===
        # loss += λ * ((x_0_pred[:, :, 0] - start) ** 2).mean()
        # loss += λ * ((x_0_pred[:, :, -1] - goal) ** 2).mean()

        if t > 0:
            noise = torch.randn_like(x)
            x = alpha_bar_prev.sqrt() * x_0_pred + (1 - alpha_bar_prev).sqrt() * noise
        else:
            x = x_0_pred

    return x


