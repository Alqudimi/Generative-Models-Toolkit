import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
from typing import Dict, Any, Optional
from .metrics import EvaluationMetrics

# Copyright (c) 2026 Abdulaziz Alqudimi

class ModelEvaluator:
    """
    فئة شاملة لتقييم نماذج التوليد على مجموعات البيانات المختلفة.
    """
    
    def __init__(self, model: nn.Module, device: torch.device, config: Dict[str, Any]):
        self.model = model.to(device).eval()
        self.device = device
        self.config = config
        self.metrics = EvaluationMetrics(device)
        self.evaluation_results = {}
    
    @torch.no_grad()
    def evaluate_reconstruction(self, dataloader: DataLoader, num_batches: Optional[int] = None) -> Dict[str, float]:
        """
        تقييم جودة إعادة البناء على مجموعة بيانات.
        
        Args:
            dataloader: محمل البيانات
            num_batches: عدد الدفعات للتقييم (None = جميع الدفعات)
        
        Returns:
            قاموس بنتائج المقاييس
        """
        all_metrics = {}
        batch_count = 0
        
        for batch_idx, data in enumerate(dataloader):
            if num_batches and batch_idx >= num_batches:
                break
            
            # التعامل مع البيانات التي قد تحتوي على تسميات
            if isinstance(data, (list, tuple)):
                images = data[0]
                labels = data[1] if len(data) > 1 else None
            else:
                images = data
                labels = None
            
            images = images.to(self.device)
            
            # التمرير الأمامي
            if hasattr(self.model, 'forward') and labels is not None:
                # للنماذج الشرطية
                outputs = self.model(images, labels)
                reconstructed = outputs[0]
            else:
                # للنماذج العادية
                outputs = self.model(images)
                reconstructed = outputs[0]
            
            # حساب المقاييس
            batch_metrics = self.metrics.evaluate(
                images, 
                reconstructed,
                metrics=self.config['evaluation'].get('metrics', ['mse', 'psnr'])
            )
            
            # تجميع النتائج
            for key, value in batch_metrics.items():
                if key not in all_metrics:
                    all_metrics[key] = []
                all_metrics[key].append(value)
            
            batch_count += 1
        
        # حساب المتوسطات
        avg_metrics = {key: sum(values) / len(values) for key, values in all_metrics.items()}
        
        logging.info(f"Reconstruction Evaluation ({batch_count} batches): {avg_metrics}")
        return avg_metrics
    
    @torch.no_grad()
    def evaluate_generation(self, num_samples: int = 100) -> Dict[str, float]:
        """
        تقييم جودة الصور المولدة.
        
        Args:
            num_samples: عدد العينات المراد توليدها
        
        Returns:
            قاموس بنتائج المقاييس
        """
        # توليد عينات
        generated_images = self._generate_samples(num_samples)
        
        # حساب IS (Inception Score) للصور المولدة
        is_mean, is_std = self.metrics.calculator.calculate_inception_score(generated_images)
        
        results = {
            'is_mean': is_mean,
            'is_std': is_std,
            'num_samples': num_samples
        }
        
        logging.info(f"Generation Evaluation: IS={is_mean:.4f}±{is_std:.4f}")
        return results
    
    @torch.no_grad()
    def _generate_samples(self, num_samples: int) -> torch.Tensor:
        """
        توليد عينات من النموذج.
        """
        if hasattr(self.model, 'sample'):
            # للنماذج التي لها دالة sample
            samples = self.model.sample(num_samples, self.device)
        else:
            # توليد عشوائي من الفضاء الكامن
            latent_dim = self.config['model'].get('latent_dim', 128)
            z = torch.randn(num_samples, latent_dim).to(self.device)
            
            if hasattr(self.model, 'decoder'):
                samples = self.model.decoder(z)
            else:
                raise ValueError("النموذج لا يحتوي على دالة sample أو decoder")
        
        return samples
    
    @torch.no_grad()
    def evaluate_latent_space(self, dataloader: DataLoader, num_samples: int = 1000) -> Dict[str, Any]:
        """
        تقييم خصائص الفضاء الكامن.
        
        Args:
            dataloader: محمل البيانات
            num_samples: عدد العينات للتحليل
        
        Returns:
            قاموس بإحصائيات الفضاء الكامن
        """
        latents = []
        batch_count = 0
        
        for batch_idx, data in enumerate(dataloader):
            # التعامل مع البيانات التي قد تحتوي على تسميات
            if isinstance(data, (list, tuple)):
                images = data[0]
            else:
                images = data
            
            images = images.to(self.device)
            
            # الحصول على الفضاء الكامن
            if hasattr(self.model, 'encoder'):
                mu, _ = self.model.encoder(images)
                latents.append(mu.cpu().numpy())
            
            batch_count += 1
            if batch_count * len(images) >= num_samples:
                break
        
        if not latents:
            logging.warning("لم يتمكن من استخراج الفضاء الكامن")
            return {}
        
        import numpy as np
        latents = np.concatenate(latents, axis=0)[:num_samples]
        
        results = {
            'latent_mean': float(np.mean(latents)),
            'latent_std': float(np.std(latents)),
            'latent_min': float(np.min(latents)),
            'latent_max': float(np.max(latents)),
            'num_samples': len(latents)
        }
        
        logging.info(f"Latent Space Analysis: {results}")
        return results
    
    def full_evaluation(self, train_loader: DataLoader, val_loader: DataLoader, 
                       test_loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        """
        تقييم شامل على جميع مجموعات البيانات.
        
        Args:
            train_loader: محمل بيانات التدريب
            val_loader: محمل بيانات التحقق
            test_loader: محمل بيانات الاختبار (اختياري)
        
        Returns:
            قاموس شامل بنتائج التقييم
        """
        results = {}
        
        # تقييم التدريب
        logging.info("Evaluating on training set...")
        results['train_reconstruction'] = self.evaluate_reconstruction(train_loader, num_batches=10)
        
        # تقييم التحقق
        logging.info("Evaluating on validation set...")
        results['val_reconstruction'] = self.evaluate_reconstruction(val_loader)
        
        # تقييم الاختبار
        if test_loader:
            logging.info("Evaluating on test set...")
            results['test_reconstruction'] = self.evaluate_reconstruction(test_loader)
        
        # تقييم التوليد
        logging.info("Evaluating generation quality...")
        results['generation'] = self.evaluate_generation(num_samples=100)
        
        # تحليل الفضاء الكامن
        logging.info("Analyzing latent space...")
        results['latent_space'] = self.evaluate_latent_space(val_loader)
        
        self.evaluation_results = results
        return results
    
    def print_summary(self):
        """
        طباعة ملخص نتائج التقييم.
        """
        if not self.evaluation_results:
            logging.warning("لا توجد نتائج تقييم للطباعة")
            return
        
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        for key, value in self.evaluation_results.items():
            print(f"\n{key.upper()}:")
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, float):
                        print(f"  {sub_key}: {sub_value:.6f}")
                    else:
                        print(f"  {sub_key}: {sub_value}")
            else:
                print(f"  {value}")
        
        print("\n" + "="*60)
