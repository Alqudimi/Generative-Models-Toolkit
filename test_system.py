import torch
import os
import shutil
import logging
from PIL import Image
import numpy as np

from generative_platform.datasets.data_manager import DataManager
from generative_platform.models.vae import BaseVAE
from generative_platform.models.losses import VAELoss
from generative_platform.training.trainer import Trainer
from generative_platform.generation.generator import ImageGenerator

# Copyright (c) 2026 Abdulaziz Alqudimi

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def create_dummy_dataset(path: str, num_images: int = 10, size: int = 128):
    """
    إنشاء مجموعة بيانات وهمية للاختبار.
    """
    os.makedirs(path, exist_ok=True)
    for i in range(num_images):
        img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        Image.fromarray(img).save(os.path.join(path, f"test_{i}.png"))
    log.info(f"Created dummy dataset with {num_images} images at {path}")

def test_pipeline():
    # 1. إعداد البيانات
    data_path = "data/test_images"
    create_dummy_dataset(data_path, num_images=16)
    
    # تكوين مصغر للاختبار
    config = {
        'experiment_name': 'test_run',
        'output_dir': 'experiments',
        'dataset': {
            'name': 'test',
            'root_path': data_path,
            'format': ['png'],
            'image_size': 128,
            'num_channels': 3
        },
        'dataloader': {
            'batch_size': 4,
            'num_workers': 0,
            'pin_memory': False,
            'shuffle': True,
            'drop_last': True
        },
        'preprocessing': {
            'center_crop': True,
            'normalize': True,
            'augmentation': None
        },
        'model': {
            'type': 'VAE',
            'latent_dim': 16,
            'hidden_dims': [32, 64],
            'beta': 1.0
        },
        'training': {
            'epochs': 2,
            'learning_rate': 0.001,
            'weight_decay': 0.0001,
            'gradient_clipping': 1.0
        },
        'logging': {
            'tensorboard': False,
            'save_interval': 1
        },
        'generation': {
            'num_samples': 4
        }
    }

    device = torch.device("cpu") # استخدام CPU للاختبار السريع
    
    log.info("Testing DataManager...")
    dm = DataManager(config)
    loader = dm.get_dataloader(is_train=True)
    batch = next(iter(loader))
    assert batch.shape == (4, 3, 128, 128), f"Expected (4, 3, 128, 128), got {batch.shape}"
    log.info("DataManager test passed.")

    log.info("Testing Model...")
    model = BaseVAE(in_channels=3, latent_dim=16, hidden_dims=[32, 64]).to(device)
    outputs = model(batch)
    assert len(outputs) == 4, "Model should return 4 outputs: [recon, x, mu, logvar]"
    assert outputs[0].shape == batch.shape, "Reconstructed image shape mismatch"
    log.info("Model test passed.")

    log.info("Testing Loss...")
    loss_fn = VAELoss()
    losses = loss_fn(*outputs)
    assert 'loss' in losses, "Loss dictionary missing 'loss' key"
    log.info("Loss test passed.")

    log.info("Testing Trainer...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    trainer = Trainer(model, loader, loader, loss_fn, optimizer, None, config, device)
    trainer.train()
    assert os.path.exists("experiments/test_run/checkpoints/best_model.pt"), "Best model not saved"
    log.info("Trainer test passed.")

    log.info("Testing Generator...")
    gen = ImageGenerator(model, device, "experiments/test_run/generated_images")
    gen.generate_samples(num_samples=4)
    assert os.path.exists("experiments/test_run/generated_images/samples.png"), "Samples not generated"
    log.info("Generator test passed.")

    log.info("System verification successful! All modules are functioning correctly.")

if __name__ == "__main__":
    try:
        test_pipeline()
    finally:
        # تنظيف ملفات الاختبار
        if os.path.exists("data/test_images"):
            shutil.rmtree("data/test_images")
        # if os.path.exists("experiments/test_run"):
        #     shutil.rmtree("experiments/test_run")
