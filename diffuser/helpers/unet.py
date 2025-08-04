import torch
import torch.nn as nn
import torch.nn.functional as F


class Mish(nn.Module):
    def forward(self, x):        
        return x * torch.tanh(F.softplus(x))


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)
        return emb


class ResidualBlock(nn.Module):
    def __init__(self, channels, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(1, channels)
        self.time_mlp = nn.Linear(time_emb_dim, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(1, channels)
        self.mish = Mish()

    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.gn1(h)
        h = h + self.time_mlp(t_emb).unsqueeze(-1)
        h = self.mish(h)
        h = self.conv2(h)
        h = self.gn2(h)
        h = self.mish(h)
        return x + h


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.res = ResidualBlock(in_channels, time_emb_dim)
        self.down = nn.Conv1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x, t):
        x = self.res(x, t)
        return self.down(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.res = ResidualBlock(in_channels, time_emb_dim)
        self.up = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x, t):
        x = self.res(x, t)
        return self.up(x)


class DiffusionUNet1D(nn.Module):
    def __init__(self, input_channels=2, base_channels=32, time_emb_dim=128):
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            Mish(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )

        self.init_conv = nn.Conv1d(input_channels, base_channels, kernel_size=3, padding=1)

        self.down1 = DownBlock(base_channels, base_channels * 2, time_emb_dim)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4, time_emb_dim)

        self.middle = ResidualBlock(base_channels * 4, time_emb_dim)

        self.up2 = UpBlock(base_channels * 4, base_channels * 2, time_emb_dim)
        self.up1 = UpBlock(base_channels * 2, base_channels, time_emb_dim)

        self.final_conv = nn.Conv1d(base_channels, input_channels, kernel_size=1)

    def forward(self, x, t):
        t_emb = self.time_embedding(t)

        x1 = self.init_conv(x)                     # [B, C, T]
        x2 = self.down1(x1, t_emb)                # [B, 2C, T/2]
        x3 = self.down2(x2, t_emb)                # [B, 4C, T/4]

        x4 = self.middle(x3, t_emb)

        x5 = self.up2(x4, t_emb) + x2             # skip connection
        # print(x1.shape, self.up1(x5, t_emb).shape)
        x6 = self.up1(x5, t_emb) + x1

        return self.final_conv(x6)                # predict epsilon (noise)


