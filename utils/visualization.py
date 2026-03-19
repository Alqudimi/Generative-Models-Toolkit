import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision.utils import make_grid
import seaborn as sns
import os
from typing import List, Optional, Tuple

# Copyright (c) 2026 Abdulaziz Alqudimi

class Visualizer:
    """
    فئة شاملة لتصور نتائج النماذج والبيانات.
    """
    
    def __init__(self, output_dir: str = "visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
    
    @staticmethod
    def denormalize(tensor: torch.Tensor) -> torch.Tensor:
        """
        إلغاء التطبيع من الصور.
        """
        return (tensor + 1.0) / 2.0
    
    def plot_reconstructions(self, original: torch.Tensor, reconstructed: torch.Tensor, 
                            num_samples: int = 8, filename: str = "reconstructions.png"):
        """
        رسم الصور الأصلية والمعاد بناؤها جنباً إلى جنب.
        """
        original = self.denormalize(original[:num_samples])
        reconstructed = self.denormalize(reconstructed[:num_samples])
        
        fig, axes = plt.subplots(2, num_samples, figsize=(15, 4))
        
        for i in range(num_samples):
            # الصور الأصلية
            img_orig = original[i].cpu().permute(1, 2, 0).numpy()
            axes[0, i].imshow(np.clip(img_orig, 0, 1))
            axes[0, i].set_title("Original")
            axes[0, i].axis('off')
            
            # الصور المعاد بناؤها
            img_recon = reconstructed[i].cpu().permute(1, 2, 0).numpy()
            axes[1, i].imshow(np.clip(img_recon, 0, 1))
            axes[1, i].set_title("Reconstructed")
            axes[1, i].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    
    def plot_generated_samples(self, samples: torch.Tensor, num_samples: int = 16, 
                              filename: str = "generated_samples.png", nrow: int = 4):
        """
        رسم عينات مولدة من النموذج.
        """
        samples = self.denormalize(samples[:num_samples])
        grid = make_grid(samples, nrow=nrow, normalize=False)
        
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(grid.cpu().permute(1, 2, 0).numpy())
        ax.axis('off')
        ax.set_title("Generated Samples")
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    
    def plot_interpolation(self, interpolated: torch.Tensor, steps: int = 10, 
                          filename: str = "interpolation.png"):
        """
        رسم عملية الاستكمال بين نقطتين في الفضاء الكامن.
        """
        interpolated = self.denormalize(interpolated)
        grid = make_grid(interpolated, nrow=steps, normalize=False)
        
        fig, ax = plt.subplots(figsize=(15, 3))
        ax.imshow(grid.cpu().permute(1, 2, 0).numpy())
        ax.axis('off')
        ax.set_title("Latent Space Interpolation")
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    
    def plot_latent_distribution(self, latents: np.ndarray, labels: Optional[np.ndarray] = None,
                                filename: str = "latent_distribution.png"):
        """
        رسم توزيع الفضاء الكامن.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # الرسم البياني الأول: توزيع المتوسطات
        axes[0].hist(latents.flatten(), bins=50, alpha=0.7, edgecolor='black')
        axes[0].set_title("Latent Space Distribution")
        axes[0].set_xlabel("Latent Value")
        axes[0].set_ylabel("Frequency")
        axes[0].grid(True, alpha=0.3)
        
        # الرسم البياني الثاني: الانحراف المعياري
        if latents.ndim > 1:
            latent_std = np.std(latents, axis=0)
            axes[1].plot(latent_std, marker='o', linestyle='-', linewidth=2)
            axes[1].set_title("Latent Dimension Variance")
            axes[1].set_xlabel("Dimension")
            axes[1].set_ylabel("Standard Deviation")
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    
    def plot_training_curves(self, train_losses: List[float], val_losses: List[float],
                            filename: str = "training_curves.png"):
        """
        رسم منحنيات التدريب والتحقق.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(train_losses) + 1)
        ax.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        ax.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training and Validation Loss', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    
    def plot_metrics_comparison(self, metrics_dict: dict, filename: str = "metrics_comparison.png"):
        """
        رسم مقارنة المقاييس المختلفة.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        keys = list(metrics_dict.keys())
        values = list(metrics_dict.values())
        
        bars = ax.bar(keys, values, color=plt.cm.Set3(range(len(keys))))
        
        # إضافة القيم على الأعمدة
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title('Evaluation Metrics Comparison', fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    
    def plot_class_distribution(self, labels: np.ndarray, filename: str = "class_distribution.png"):
        """
        رسم توزيع الفئات.
        """
        from collections import Counter
        label_counts = Counter(labels)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        classes = sorted(label_counts.keys())
        counts = [label_counts[c] for c in classes]
        
        bars = ax.bar([str(c) for c in classes], counts, color=plt.cm.Set2(range(len(classes))))
        
        # إضافة القيم على الأعمدة
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Class Distribution', fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    
    def create_comparison_grid(self, images_dict: dict, filename: str = "comparison_grid.png"):
        """
        إنشاء شبكة مقارنة لصور متعددة.
        """
        num_types = len(images_dict)
        num_samples = len(list(images_dict.values())[0])
        
        fig = plt.figure(figsize=(num_samples * 2, num_types * 2))
        gs = gridspec.GridSpec(num_types, num_samples, figure=fig)
        
        for row, (label, images) in enumerate(images_dict.items()):
            for col, img in enumerate(images[:num_samples]):
                ax = fig.add_subplot(gs[row, col])
                img_np = self.denormalize(img).cpu().permute(1, 2, 0).numpy()
                ax.imshow(np.clip(img_np, 0, 1))
                ax.axis('off')
                if col == 0:
                    ax.set_ylabel(label, fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
