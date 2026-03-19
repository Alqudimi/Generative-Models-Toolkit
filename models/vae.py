import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any

# Copyright (c) 2026 Abdulaziz Alqudimi

class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class Encoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dims: List[int], latent_dim: int, input_size: int = 128):
        super(Encoder, self).__init__()
        
        modules = []
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, h_dim, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU()
                )
            )
            in_channels = h_dim
            
        self.encoder = nn.Sequential(*modules)
        
        # حساب الحجم النهائي تلقائيًا
        self.final_size = input_size // (2 ** len(hidden_dims))
        self.flatten_dim = hidden_dims[-1] * (self.final_size ** 2)
        
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_var = nn.Linear(self.flatten_dim, latent_dim)

    def forward(self, x):
        result = self.encoder(x)
        result = torch.flatten(result, start_dim=1)
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        return mu, log_var

class Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dims: List[int], out_channels: int, input_size: int = 128):
        super(Decoder, self).__init__()
        
        self.hidden_dims = hidden_dims.copy()
        self.final_size = input_size // (2 ** len(hidden_dims))
        self.flatten_dim = hidden_dims[-1] * (self.final_size ** 2)
        
        self.decoder_input = nn.Linear(latent_dim, self.flatten_dim)
        
        self.hidden_dims.reverse()
        modules = []
        for i in range(len(self.hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(self.hidden_dims[i], self.hidden_dims[i+1], kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.BatchNorm2d(self.hidden_dims[i+1]),
                    nn.LeakyReLU()
                )
            )
            
        self.decoder = nn.Sequential(*modules)
        
        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(self.hidden_dims[-1], self.hidden_dims[-1], kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(self.hidden_dims[-1]),
            nn.LeakyReLU(),
            nn.Conv2d(self.hidden_dims[-1], out_channels, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, z):
        result = self.decoder_input(z)
        result = result.view(-1, self.hidden_dims[0], self.final_size, self.final_size)
        result = self.decoder(result)
        result = self.final_layer(result)
        return result

class BaseVAE(nn.Module):
    def __init__(self, in_channels: int, latent_dim: int, hidden_dims: List[int] = None, input_size: int = 128):
        super(BaseVAE, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [32, 64, 128, 256, 512]
            
        self.encoder = Encoder(in_channels, hidden_dims, latent_dim, input_size)
        self.decoder = Decoder(latent_dim, hidden_dims, in_channels, input_size)
        self.latent_dim = latent_dim

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        return [self.decoder(z), x, mu, log_var]

    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(num_samples, self.latent_dim).to(device)
        samples = self.decoder(z)
        return samples

    def generate(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward(x)[0]
