import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Any
from scipy.linalg import sqrtm
from torchvision.models import inception_v3
import logging

# Copyright (c) 2026 Abdulaziz Alqudimi

class MetricsCalculator:
    """
    حاسبة المقاييس المتقدمة لتقييم نماذج التوليد.
    تدعم FID (Fréchet Inception Distance)، IS (Inception Score)، و MSE.
    """
    
    def __init__(self, device: torch.device):
        self.device = device
        self._load_inception_model()
    
    def _load_inception_model(self):
        """
        تحميل نموذج Inception V3 المسبق التدريب.
        """
        self.inception_model = inception_v3(pretrained=True, transform_input=False).to(self.device)
        self.inception_model.eval()
        
        # إزالة الطبقة الأخيرة للحصول على الخصائص
        self.inception_model.fc = nn.Identity()
        
        for param in self.inception_model.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def _get_inception_features(self, images: torch.Tensor) -> np.ndarray:
        """
        الحصول على خصائص Inception من الصور.
        
        Args:
            images: موتر الصور بحجم (N, 3, 299, 299)
        
        Returns:
            مصفوفة الخصائص بحجم (N, 2048)
        """
        # تحويل الصور إلى الحجم المطلوب
        if images.shape[2] != 299 or images.shape[3] != 299:
            images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        
        # تطبيع الصور
        images = (images - 0.5) / 0.5
        
        # الحصول على الخصائص
        features = self.inception_model(images)
        return features.cpu().numpy()
    
    def calculate_fid(self, real_images: torch.Tensor, generated_images: torch.Tensor) -> float:
        """
        حساب Fréchet Inception Distance (FID).
        مقياس لقياس الفرق بين توزيع الصور الحقيقية والمولدة.
        
        Args:
            real_images: موتر الصور الحقيقية
            generated_images: موتر الصور المولدة
        
        Returns:
            قيمة FID (أقل = أفضل)
        """
        # الحصول على الخصائص
        real_features = self._get_inception_features(real_images)
        gen_features = self._get_inception_features(generated_images)
        
        # حساب المتوسط والتباين المشترك
        mu_real = np.mean(real_features, axis=0)
        mu_gen = np.mean(gen_features, axis=0)
        
        sigma_real = np.cov(real_features.T)
        sigma_gen = np.cov(gen_features.T)
        
        # حساب FID
        diff = mu_real - mu_gen
        covmean = sqrtm(sigma_real @ sigma_gen)
        
        # التعامل مع الأرقام المعقدة
        if np.iscomplexobj(covmean):
            covmean = np.real(covmean)
        
        fid = np.sum(diff ** 2) + np.trace(sigma_real + sigma_gen - 2 * covmean)
        return float(fid)
    
    @torch.no_grad()
    def calculate_inception_score(self, generated_images: torch.Tensor, num_splits: int = 10) -> Tuple[float, float]:
        """
        حساب Inception Score (IS).
        مقياس لقياس جودة الصور المولدة والتنوع.
        
        Args:
            generated_images: موتر الصور المولدة
            num_splits: عدد التقسيمات للحساب
        
        Returns:
            (IS mean, IS std)
        """
        # الحصول على الخصائص
        features = self._get_inception_features(generated_images)
        
        # حساب الاحتمالات
        inception_model_for_probs = inception_v3(pretrained=True, transform_input=False).to(self.device)
        inception_model_for_probs.eval()
        
        # تحويل الصور إلى الحجم المطلوب
        if generated_images.shape[2] != 299 or generated_images.shape[3] != 299:
            images = F.interpolate(generated_images, size=(299, 299), mode='bilinear', align_corners=False)
        else:
            images = generated_images
        
        # تطبيع الصور
        images = (images - 0.5) / 0.5
        
        # الحصول على الاحتمالات
        with torch.no_grad():
            probs = F.softmax(inception_model_for_probs(images), dim=1).cpu().numpy()
        
        # حساب IS
        scores = []
        split_size = len(probs) // num_splits
        
        for i in range(num_splits):
            start = i * split_size
            end = (i + 1) * split_size if i < num_splits - 1 else len(probs)
            
            split_probs = probs[start:end]
            marginal = np.mean(split_probs, axis=0)
            
            kl_div = np.sum(split_probs * (np.log(split_probs + 1e-10) - np.log(marginal + 1e-10)), axis=1)
            scores.append(np.exp(np.mean(kl_div)))
        
        return float(np.mean(scores)), float(np.std(scores))
    
    @staticmethod
    def calculate_mse(real_images: torch.Tensor, generated_images: torch.Tensor) -> float:
        """
        حساب Mean Squared Error (MSE).
        مقياس بسيط لقياس الفرق بين الصور الحقيقية والمولدة.
        
        Args:
            real_images: موتر الصور الحقيقية
            generated_images: موتر الصور المولدة
        
        Returns:
            قيمة MSE
        """
        mse = F.mse_loss(real_images, generated_images)
        return float(mse.item())
    
    @staticmethod
    def calculate_psnr(real_images: torch.Tensor, generated_images: torch.Tensor) -> float:
        """
        حساب Peak Signal-to-Noise Ratio (PSNR).
        مقياس لجودة الصور المعاد بناؤها.
        
        Args:
            real_images: موتر الصور الحقيقية
            generated_images: موتر الصور المولدة
        
        Returns:
            قيمة PSNR (بالديسيبل)
        """
        mse = F.mse_loss(real_images, generated_images)
        if mse == 0:
            return float('inf')
        
        max_pixel = 1.0  # الصور معيارية بين -1 و 1
        psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
        return float(psnr.item())
    
    @staticmethod
    def calculate_ssim(real_images: torch.Tensor, generated_images: torch.Tensor, 
                      window_size: int = 11, sigma: float = 1.5) -> float:
        """
        حساب Structural Similarity Index (SSIM).
        مقياس يأخذ في الاعتبار الإدراك البشري للجودة.
        
        Args:
            real_images: موتر الصور الحقيقية
            generated_images: موتر الصور المولدة
            window_size: حجم النافذة
            sigma: الانحراف المعياري للنافذة
        
        Returns:
            قيمة SSIM (بين -1 و 1)
        """
        # إنشاء نافذة غاوسية
        kernel = torch.exp(-(torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2) ** 2 / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        kernel = kernel.unsqueeze(0).unsqueeze(0)
        
        # حساب المتوسطات المحلية
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        mu1 = F.conv2d(real_images, kernel, padding=window_size // 2)
        mu2 = F.conv2d(generated_images, kernel, padding=window_size // 2)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(real_images ** 2, kernel, padding=window_size // 2) - mu1_sq
        sigma2_sq = F.conv2d(generated_images ** 2, kernel, padding=window_size // 2) - mu2_sq
        sigma12 = F.conv2d(real_images * generated_images, kernel, padding=window_size // 2) - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        
        return float(ssim_map.mean().item())


class EvaluationMetrics:
    """
    فئة شاملة لتتبع ودمج جميع المقاييس.
    """
    
    def __init__(self, device: torch.device):
        self.device = device
        self.calculator = MetricsCalculator(device)
        self.metrics_history = {}
    
    def evaluate(self, real_images: torch.Tensor, generated_images: torch.Tensor, 
                 metrics: list = None) -> Dict[str, float]:
        """
        تقييم شامل باستخدام مقاييس متعددة.
        
        Args:
            real_images: موتر الصور الحقيقية
            generated_images: موتر الصور المولدة
            metrics: قائمة المقاييس المطلوبة
        
        Returns:
            قاموس بنتائج المقاييس
        """
        if metrics is None:
            metrics = ['mse', 'psnr', 'fid']
        
        results = {}
        
        if 'mse' in metrics:
            results['mse'] = self.calculator.calculate_mse(real_images, generated_images)
        
        if 'psnr' in metrics:
            results['psnr'] = self.calculator.calculate_psnr(real_images, generated_images)
        
        if 'ssim' in metrics:
            results['ssim'] = self.calculator.calculate_ssim(real_images, generated_images)
        
        if 'fid' in metrics:
            results['fid'] = self.calculator.calculate_fid(real_images, generated_images)
        
        if 'is' in metrics:
            is_mean, is_std = self.calculator.calculate_inception_score(generated_images)
            results['is_mean'] = is_mean
            results['is_std'] = is_std
        
        return results
    
    def log_metrics(self, epoch: int, metrics: Dict[str, float]):
        """
        تسجيل المقاييس لفترة زمنية معينة.
        """
        if epoch not in self.metrics_history:
            self.metrics_history[epoch] = {}
        
        self.metrics_history[epoch].update(metrics)
        logging.info(f"Epoch {epoch}: {metrics}")
