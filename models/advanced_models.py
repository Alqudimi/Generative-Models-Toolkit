import torch
import torch.nn as nn
import torch.nn.functional as F
from .vae import BaseVAE, Encoder, Decoder
from typing import List, Tuple, Optional, Dict, Any

# Copyright (c) 2026 Abdulaziz Alqudimi

class BetaVAE(BaseVAE):
    """
    نموذج Beta-VAE: يضيف معامل بيتا (Beta) للتحكم في التفكك (Disentanglement).
    يسمح بالتحكم في التوازن بين دقة إعادة البناء والتفكك في الفضاء الكامن.
    """
    def __init__(self, in_channels: int, latent_dim: int, beta: float = 1.0, hidden_dims: List[int] = None, input_size: int = 128):
        super(BetaVAE, self).__init__(in_channels, latent_dim, hidden_dims, input_size)
        self.beta = beta

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        التمرير الأمامي مع دعم معامل بيتا.
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        recon_x = self.decoder(z)
        return [recon_x, x, mu, log_var, self.beta]


class ConditionalVAE(BaseVAE):
    """
    نموذج Conditional VAE (CVAE): يسمح بتوليد الصور بناءً على فئة معينة (Label).
    يدمج المعلومات الشرطية في كل من المشفر وفك التشفير.
    """
    def __init__(self, in_channels: int, num_classes: int, latent_dim: int, hidden_dims: List[int] = None, input_size: int = 128):
        super(ConditionalVAE, self).__init__(in_channels, latent_dim, hidden_dims, input_size)
        self.num_classes = num_classes
        
        # تضمين التسميات (Label Embedding)
        self.label_embedding_dim = latent_dim // 2
        self.label_embedding = nn.Embedding(num_classes, self.label_embedding_dim)
        
        # طبقات خطية لدمج التسميات مع الفضاء الكامن
        self.fc_mu_cond = nn.Linear(latent_dim + self.label_embedding_dim, latent_dim)
        self.fc_var_cond = nn.Linear(latent_dim + self.label_embedding_dim, latent_dim)
        
        # فك التشفير الشرطي
        self.decoder_input_cond = nn.Linear(latent_dim + self.label_embedding_dim, 
                                            self.decoder.flatten_dim)
        
    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> List[torch.Tensor]:
        """
        التمرير الأمامي مع دعم التسميات الشرطية.
        """
        # المشفر الأساسي
        mu, log_var = self.encoder(x)
        
        # تضمين التسميات
        embedded_labels = self.label_embedding(labels)
        
        # دمج التسميات مع الفضاء الكامن
        mu_cond = torch.cat([mu, embedded_labels], dim=1)
        log_var_cond = torch.cat([log_var, embedded_labels], dim=1)
        
        # تحديث mu و log_var
        mu = self.fc_mu_cond(mu_cond)
        log_var = self.fc_var_cond(log_var_cond)
        
        # العينة من التوزيع الطبيعي
        z = self.reparameterize(mu, log_var)
        
        # دمج z مع التسميات المضمنة للفك
        z_cond = torch.cat([z, embedded_labels], dim=1)
        
        # فك التشفير
        recon_x = self.decoder_input_cond(z_cond)
        recon_x = recon_x.view(-1, self.decoder.hidden_dims[0], self.decoder.final_size, self.decoder.final_size)
        recon_x = self.decoder.decoder(recon_x)
        recon_x = self.decoder.final_layer(recon_x)
        
        return [recon_x, x, mu, log_var]
    
    def sample_with_label(self, num_samples: int, label: int, device: torch.device) -> torch.Tensor:
        """
        توليد عينات بناءً على تسمية معينة.
        """
        z = torch.randn(num_samples, self.latent_dim).to(device)
        label_tensor = torch.full((num_samples,), label, dtype=torch.long).to(device)
        embedded_labels = self.label_embedding(label_tensor)
        z_cond = torch.cat([z, embedded_labels], dim=1)
        
        recon_x = self.decoder_input_cond(z_cond)
        recon_x = recon_x.view(-1, self.decoder.hidden_dims[0], self.decoder.final_size, self.decoder.final_size)
        recon_x = self.decoder.decoder(recon_x)
        recon_x = self.decoder.final_layer(recon_x)
        return recon_x


class VectorQuantizer(nn.Module):
    """
    طبقة التكميم الشعاعي (Vector Quantizer) لنموذج VQ-VAE.
    تحول الفضاء الكامن المستمر إلى فضاء منفصل من خلال التكميم.
    """
    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float):
        super(VectorQuantizer, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.num_embeddings, 1.0 / self.num_embeddings)

    def forward(self, inputs):
        """
        تطبيق التكميم على المدخلات.
        """
        # تحويل المدخلات من (B, C, H, W) إلى (B, H, W, C)
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        
        # تسطيح المدخلات
        flat_input = inputs.view(-1, self.embedding_dim)
        
        # حساب المسافات الإقليدية
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self.embedding.weight.t()))
            
        # الحصول على أقرب مؤشرات التضمين
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # التكميم
        quantized = torch.matmul(encodings, self.embedding.weight).view(input_shape)
        
        # حساب الخسارة
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        # تمرير التدرج من خلال العملية
        quantized = inputs + (quantized - inputs).detach()
        
        # حساب الدهشة (Perplexity)
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        # العودة إلى التنسيق الأصلي (B, C, H, W)
        return quantized.permute(0, 3, 1, 2).contiguous(), loss, perplexity, encoding_indices.squeeze()


class VQVAE(nn.Module):
    """
    نموذج Vector Quantized VAE (VQ-VAE): يستخدم فضاء كامنًا منفصلاً (Discrete).
    يجمع بين مميزات VAE والتكميم الشعاعي لتعلم تمثيلات منفصلة عالية الجودة.
    """
    def __init__(self, in_channels: int, embedding_dim: int, num_embeddings: int, 
                 commitment_cost: float = 0.25, input_size: int = 128):
        super(VQVAE, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        # المشفر
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, embedding_dim, kernel_size=3, padding=1)
        )
        
        # طبقة التكميم الشعاعي
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        
        # فك التشفير
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embedding_dim, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, in_channels, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        """
        التمرير الأمامي للنموذج.
        """
        # المشفر
        z = self.encoder(x)
        
        # التكميم الشعاعي
        quantized, vq_loss, perplexity, indices = self.vq(z)
        
        # فك التشفير
        x_recon = self.decoder(quantized)
        
        return [x_recon, x, vq_loss, perplexity, indices]
    
    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """
        توليد عينات عشوائية من الفضاء الكامن المنفصل.
        """
        # اختيار مؤشرات عشوائية من التضمينات
        indices = torch.randint(0, self.num_embeddings, (num_samples, 1, 4, 4)).to(device)
        
        # الحصول على التضمينات المقابلة
        quantized = self.vq.embedding(indices.view(-1)).view(num_samples, 4, 4, self.embedding_dim)
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        
        # فك التشفير
        samples = self.decoder(quantized)
        return samples
