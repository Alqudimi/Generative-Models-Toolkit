
import pytest
import torch
import os
import shutil
import numpy as np
from PIL import Image
from omegaconf import DictConfig

@pytest.fixture(scope="session")
def dummy_config():
    """
    تكوين وهمي للاختبارات.
    """
    config = DictConfig({
        'experiment_name': 'test_run',
        'output_dir': 'experiments',
        'dataset': {
            'name': 'test',
            'root_path': 'data/test_images',
            'format': ['png'],
            'image_size': 64,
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
            'beta': 1.0,
            'num_classes': 10, # لـ ConditionalVAE
            'embedding_dim': 32, # لـ VQVAE
            'num_embeddings': 128, # لـ VQVAE
            'commitment_cost': 0.25 # لـ VQVAE
        },
        'training': {
            'epochs': 1,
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
    })
    return config

@pytest.fixture(scope="session")
def dummy_dataset_path(dummy_config):
    """
    إنشاء مجموعة بيانات وهمية للاختبار وحذفها بعد الانتهاء.
    """
    path = dummy_config.dataset.root_path
    num_images = 16
    size = dummy_config.dataset.image_size
    
    os.makedirs(path, exist_ok=True)
    for i in range(num_images):
        img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        Image.fromarray(img).save(os.path.join(path, f"test_{i}.png"))
    
    yield path
    
    if os.path.exists(path):
        shutil.rmtree(path)

@pytest.fixture(scope="session")
def device():
    """
    جهاز الاختبار (CPU).
    """
    return torch.device("cpu")

@pytest.fixture
def dummy_images(dummy_config, device):
    """
    إنشاء صور وهمية للاختبار.
    """
    batch_size = dummy_config.dataloader.batch_size
    num_channels = dummy_config.dataset.num_channels
    image_size = dummy_config.dataset.image_size
    return torch.randn(batch_size, num_channels, image_size, image_size).to(device)

@pytest.fixture
def dummy_labels(dummy_config, device):
    """
    إنشاء تسميات وهمية للاختبار.
    """
    batch_size = dummy_config.dataloader.batch_size
    num_classes = dummy_config.model.num_classes
    return torch.randint(0, num_classes, (batch_size,)).to(device)
