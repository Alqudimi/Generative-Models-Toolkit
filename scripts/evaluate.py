#!/usr/bin/env python3
"""
سكربت التقييم الشامل للنماذج.

الاستخدام:
    python evaluate.py --model_path path/to/model.pt --data_dir path/to/data --config config.yaml
"""

import torch
import argparse
import os
from pathlib import Path
import sys
import json
from omegaconf import OmegaConf

# إضافة المسار الأب إلى sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from generative_platform.models.vae import BaseVAE
from generative_platform.models.advanced_models import BetaVAE, ConditionalVAE, VQVAE
from generative_platform.datasets.data_manager import DataManager
from generative_platform.evaluation.evaluator import ModelEvaluator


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


def main():
    parser = argparse.ArgumentParser(description="سكربت التقييم الشامل للنماذج")
    
    parser.add_argument('--model_path', type=str, required=True, help='مسار النموذج المدرب')
    parser.add_argument('--model_type', type=str, default='VAE', 
                       choices=['VAE', 'Beta-VAE', 'VQ-VAE', 'CVAE'],
                       help='نوع النموذج')
    parser.add_argument('--config', type=str, required=True, help='مسار ملف الإعدادات')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results', 
                       help='مجلد المخرجات')
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'cuda', 'cpu'],
                       help='الجهاز المستخدم')
    parser.add_argument('--num_batches', type=int, default=None, 
                       help='عدد الدفعات للتقييم (None = جميع الدفعات)')
    
    args = parser.parse_args()
    
    # إعداد الجهاز
    if args.device == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    # تحميل الإعدادات
    config = OmegaConf.load(args.config)
    
    # تحميل النموذج
    model, model_config, device = load_model(args.model_path, args.model_type, device)
    
    # تحديث الإعدادات
    config = OmegaConf.merge(config, model_config)
    
    # إعداد مدير البيانات
    print("\n📊 إعداد مدير البيانات...")
    data_manager = DataManager(config)
    
    # الحصول على محملات البيانات
    train_loader = data_manager.get_dataloader(is_train=True, split='train')
    val_loader = data_manager.get_dataloader(is_train=False, split='val')
    test_loader = data_manager.get_dataloader(is_train=False, split='test')
    
    # إنشاء المقيم
    print("\n🔍 إنشاء المقيم...")
    evaluator = ModelEvaluator(model, device, config)
    
    # التقييم الشامل
    print("\n⏳ جاري التقييم الشامل...")
    results = evaluator.full_evaluation(train_loader, val_loader, test_loader)
    
    # طباعة الملخص
    evaluator.print_summary()
    
    # حفظ النتائج
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, 'evaluation_results.json')
    
    # تحويل النتائج إلى صيغة قابلة للتسلسل
    def convert_to_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (float, int, str, bool, type(None))):
            return obj
        else:
            return str(obj)
    
    serializable_results = convert_to_serializable(results)
    
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ تم حفظ النتائج في: {results_path}")
    
    # طباعة ملخص سريع
    print("\n" + "="*60)
    print("QUICK SUMMARY")
    print("="*60)
    print(f"Model Type: {args.model_type}")
    print(f"Device: {device}")
    print(f"Output Directory: {args.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
