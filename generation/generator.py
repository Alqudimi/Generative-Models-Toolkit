import torch
import torch.nn as nn
from torchvision.utils import save_image, make_grid
import os
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE, Isomap
import seaborn as sns

# Copyright (c) 2026 Abdulaziz Alqudimi

class ImageGenerator:
    """
    محرك التوليد المسؤول عن استنتاج الصور وتحليل الفضاء الكامن.
    """
    def __init__(self, model: nn.Module, device: torch.device, output_dir: str):
        self.model = model.to(device).eval()
        self.device = device
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    @torch.no_grad()
    def generate_samples(self, num_samples: int = 16, filename: str = "samples.png"):
        """
        توليد عينات عشوائية من الفضاء الكامن.
        """
        samples = self.model.sample(num_samples, self.device)
        # إلغاء التطبيع (Normalize inverse)
        samples = (samples + 1.0) / 2.0
        save_path = os.path.join(self.output_dir, filename)
        save_image(samples, save_path, nrow=int(np.sqrt(num_samples)))
        return save_path

    @torch.no_grad()
    def reconstruct_images(self, images: torch.Tensor, filename: str = "reconstructions.png"):
        """
        إعادة بناء الصور المعطاة للمقارنة.
        """
        images = images.to(self.device)
        recon_images = self.model.generate(images)
        
        # دمج الصور الأصلية مع المعاد بناؤها للمقارنة
        comparison = torch.cat([images[:8], recon_images[:8]])
        comparison = (comparison + 1.0) / 2.0
        save_path = os.path.join(self.output_dir, filename)
        save_image(comparison, save_path, nrow=8)
        return save_path

    @torch.no_grad()
    def interpolate_latent(self, z1: torch.Tensor, z2: torch.Tensor, steps: int = 10, filename: str = "interpolation.png"):
        """
        إجراء استكمال داخلي (Interpolation) بين نقطتين في الفضاء الكامن.
        """
        alphas = torch.linspace(0, 1, steps).to(self.device)
        z_interp = []
        for alpha in alphas:
            z_interp.append(z1 * (1 - alpha) + z2 * alpha)
        
        z_interp = torch.stack(z_interp)
        samples = self.model.decoder(z_interp)
        samples = (samples + 1.0) / 2.0
        save_path = os.path.join(self.output_dir, filename)
        save_image(samples, save_path, nrow=steps)
        return save_path

    @torch.no_grad()
    def visualize_latent_space(self, dataloader: torch.utils.data.DataLoader, num_samples: int = 1000, method: str = 'tsne'):
        """
        تصور الفضاء الكامن باستخدام تقنيات تقليل الأبعاد.
        """
        latents = []
        labels = [] # في حال وجود تسميات
        
        count = 0
        for data in dataloader:
            if count >= num_samples:
                break
            data = data.to(self.device)
            mu, _ = self.model.encoder(data)
            latents.append(mu.cpu().numpy())
            count += data.size(0)
            
        latents = np.concatenate(latents, axis=0)[:num_samples]
        
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        else:
            reducer = Isomap(n_components=2)
            
        embedded = reducer.fit_transform(latents)
        
        plt.figure(figsize=(10, 8))
        plt.scatter(embedded[:, 0], embedded[:, 1], alpha=0.5, cmap='viridis')
        plt.title(f"Latent Space Visualization ({method})")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.colorbar()
        
        save_path = os.path.join(self.output_dir, f"latent_space_{method}.png")
        plt.savefig(save_path)
        plt.close()
        return save_path
