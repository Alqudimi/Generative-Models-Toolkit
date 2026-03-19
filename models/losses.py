import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List

# Copyright (c) 2026 Abdulaziz Alqudimi

class VAELoss(nn.Module):
    """
    تنفيذ دالة خسارة VAE الكاملة (ELBO).
    """
    def __init__(self, recon_loss_type: str = 'mse', beta: float = 1.0):
        super(VAELoss, self).__init__()
        self.recon_loss_type = recon_loss_type
        self.beta = beta

    def forward(self, recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = None) -> Dict[str, torch.Tensor]:
        """
        حساب خسارة إعادة البناء وخسارة تباعد KL.
        """
        if beta is None:
            beta = self.beta
            
        # 1. خسارة إعادة البناء (Reconstruction Loss)
        if self.recon_loss_type == 'mse':
            recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        elif self.recon_loss_type == 'bce':
            # ملاحظة: BCE تتطلب أن تكون القيم بين 0 و 1
            recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')
        else:
            raise ValueError(f"نوع خسارة إعادة البناء غير مدعوم: {self.recon_loss_type}")

        # 2. خسارة تباعد KL (KL Divergence Loss)
        # KLD = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        # 3. الخسارة الكلية
        total_loss = recon_loss + beta * kld_loss

        return {
            'loss': total_loss / x.size(0),
            'reconstruction_loss': recon_loss / x.size(0),
            'kld_loss': kld_loss / x.size(0)
        }

class PerceptualLoss(nn.Module):
    """
    خسارة الإدراك (Perceptual Loss) باستخدام نموذج VGG16 لتحسين جودة الصور المولدة.
    """
    def __init__(self, device: torch.device):
        super(PerceptualLoss, self).__init__()
        from torchvision.models import vgg16
        vgg = vgg16(pretrained=True).features[:16].to(device).eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_features = self.vgg(x)
        y_features = self.vgg(y)
        return F.mse_loss(x_features, y_features)

class KLAnnealer:
    """
    مجدول لمعامل بيتا (KL Annealing) لتحسين استقرار التدريب وتجنب انهيار الفضاء الكامن.
    """
    def __init__(self, start_epoch: int, end_epoch: int, min_beta: float = 0.0, max_beta: float = 1.0):
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.min_beta = min_beta
        self.max_beta = max_beta

    def get_beta(self, current_epoch: int) -> float:
        if current_epoch < self.start_epoch:
            return self.min_beta
        if current_epoch >= self.end_epoch:
            return self.max_beta
        
        # زيادة خطية
        progress = (current_epoch - self.start_epoch) / (self.end_epoch - self.start_epoch)
        return self.min_beta + progress * (self.max_beta - self.min_beta)
