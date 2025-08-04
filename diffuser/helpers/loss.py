import torch
import torch.nn.functional as F

# === Diffusion loss function ===

class DiffusionLossInput():
    def __init__(self, model, x0, t, betas, obstacle_fn, obstacle_weight=25.0):
        self.model = model
        self.x0 = x0
        self.t = t
        self.betas = betas
        self.obstacle_fn = obstacle_fn
        self.obstacle_weight = obstacle_weight
    
    def unpack(self):
        return self.model, self.x0, self.t, self.betas, self.obstacle_fn, self.obstacle_weight

class DiffusionLoss(torch.nn.Module):
    def forward(self, dli_input):
        model, x_0, t, betas, is_obstacle_fn, obstacle_weight = dli_input.unpack()
        batch_size, channels, sample_size = x_0.shape

        alpha_bar_t = torch.cumprod(1 - betas, dim=0)[t].view(batch_size, 1, 1)

        eps = torch.randn_like(x_0)
        x_t = (alpha_bar_t.sqrt() * x_0) + ((1 - alpha_bar_t).sqrt() * eps)

        eps_theta = model(x_t, t)
        # print('heh', x_t.shape, t.shape)
        base_loss = F.mse_loss(eps_theta, eps, reduction='none')

        if is_obstacle_fn is not None:
            x_pred = (x_t - (1 - alpha_bar_t).sqrt() * eps_theta) / alpha_bar_t.sqrt()
            obstacle_mask = is_obstacle_fn(x_pred.detach()).view(batch_size, 1, 1)

            # print(base_loss.shape, obstacle_mask.shape)

            base_loss = base_loss + obstacle_weight * obstacle_mask


        base_loss = base_loss.mean()

        return base_loss
