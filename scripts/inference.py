#!/usr/bin/env python3
"""
سكربت الاستنتاج (Inference) لتوليد الصور واستخدام النموذج المدرب.

الاستخدام:
    python inference.py --model_path path/to/model.pt --num_samples 16 --output_dir ./outputs
"""

import torch
import argparse
import os
from pathlib import Path
import sys

# إضافة المسار الأب إلى sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from generative_platform.models.vae import BaseVAE
from generative_platform.models.advanced_models import BetaVAE, ConditionalVAE, VQVAE
from generative_platform.generation.generator import ImageGenerator
from generative_platform.utils.visualization import Visualizer


def load_model(model_path: str, model_type: str = "VAE", device: torch.device = None):
    """
    تحميل نموذج مدرب.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint.get('config', {})
    
    # إنشاء النموذج
    if model_type == "VAE":
        model = BaseVAE(
            in_channels=config.get('dataset', {}).get('num_channels', 3),
            latent_dim=config.get('model', {}).get('latent_dim', 128),
            hidden_dims=config.get('model', {}).get('hidden_dims', [32, 64, 128, 256, 512])
        )
    elif model_type == "Beta-VAE":
        model = BetaVAE(
            in_channels=config.get('dataset', {}).get('num_channels', 3),
            latent_dim=config.get('model', {}).get('latent_dim', 128),
            beta=config.get('model', {}).get('beta', 1.0),
            hidden_dims=config.get('model', {}).get('hidden_dims', [32, 64, 128, 256, 512])
        )
    elif model_type == "VQ-VAE":
        model = VQVAE(
            in_channels=config.get('dataset', {}).get('num_channels', 3),
            embedding_dim=config.get('model', {}).get('embedding_dim', 64),
            num_embeddings=config.get('model', {}).get('num_embeddings', 512)
        )
    else:
        raise ValueError(f"نوع نموذج غير مدعوم: {model_type}")
    
    # تحميل أوزان النموذج
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    
    print(f"✓ تم تحميل النموذج من: {model_path}")
    print(f"  النوع: {model_type}")
    print(f"  الجهاز: {device}")
    
    return model, config, device


def generate_samples(model, num_samples: int, output_dir: str, device: torch.device):
    """
    توليد عينات عشوائية.
    """
    generator = ImageGenerator(model, device, output_dir)
    
    print(f"\n🎨 توليد {num_samples} عينة...")
    output_path = generator.generate_samples(num_samples=num_samples, filename="generated_samples.png")
    print(f"✓ تم حفظ العينات في: {output_path}")
    
    return output_path


def reconstruct_images(model, images: torch.Tensor, output_dir: str, device: torch.device):
    """
    إعادة بناء الصور.
    """
    generator = ImageGenerator(model, device, output_dir)
    
    print(f"\n🔄 إعادة بناء الصور...")
    output_path = generator.reconstruct_images(images, filename="reconstructions.png")
    print(f"✓ تم حفظ الصور المعاد بناؤها في: {output_path}")
    
    return output_path


def interpolate_latent_space(model, num_steps: int, output_dir: str, device: torch.device):
    """
    الاستكمال في الفضاء الكامن.
    """
    generator = ImageGenerator(model, device, output_dir)
    
    # توليد نقطتين عشوائيتين
    latent_dim = model.latent_dim if hasattr(model, 'latent_dim') else 128
    z1 = torch.randn(1, latent_dim).to(device)
    z2 = torch.randn(1, latent_dim).to(device)
    
    print(f"\n🌀 الاستكمال بين نقطتين في الفضاء الكامن ({num_steps} خطوة)...")
    output_path = generator.interpolate_latent(z1, z2, steps=num_steps, filename="interpolation.png")
    print(f"✓ تم حفظ الاستكمال في: {output_path}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="سكربت الاستنتاج لنماذج التوليد")
    
    parser.add_argument('--model_path', type=str, required=True, help='مسار النموذج المدرب')
    parser.add_argument('--model_type', type=str, default='VAE', 
                       choices=['VAE', 'Beta-VAE', 'VQ-VAE', 'CVAE'],
                       help='نوع النموذج')
    parser.add_argument('--num_samples', type=int, default=16, help='عدد العينات المراد توليدها')
    parser.add_argument('--num_interpolation_steps', type=int, default=10, 
                       help='عدد خطوات الاستكمال')
    parser.add_argument('--output_dir', type=str, default='./inference_outputs', 
                       help='مجلد المخرجات')
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'cuda', 'cpu'],
                       help='الجهاز المستخدم')
    
    args = parser.parse_args()
    
    # إعداد الجهاز
    if args.device == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    # إنشاء مجلد المخرجات
    os.makedirs(args.output_dir, exist_ok=True)
    
    # تحميل النموذج
    model, config, device = load_model(args.model_path, args.model_type, device)
    
    # توليد العينات
    generate_samples(model, args.num_samples, args.output_dir, device)
    
    # الاستكمال
    interpolate_latent_space(model, args.num_interpolation_steps, args.output_dir, device)
    
    print(f"\n✅ انتهى الاستنتاج! جميع المخرجات محفوظة في: {args.output_dir}")


if __name__ == "__main__":
    main()
