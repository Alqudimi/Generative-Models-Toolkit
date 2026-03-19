
import pytest
import torch
from generative_platform.datasets.data_manager import DataManager

def test_data_manager_init(dummy_config, dummy_dataset_path):
    """
    اختبار تهيئة DataManager.
    """
    dm = DataManager(dummy_config)
    assert dm is not None
    assert dm.config == dummy_config

def test_get_dataloader(dummy_config, dummy_dataset_path):
    """
    اختبار الحصول على dataloader.
    """
    dm = DataManager(dummy_config)
    train_loader = dm.get_dataloader(is_train=True)
    val_loader = dm.get_dataloader(is_train=False)
    
    assert train_loader is not None
    assert val_loader is not None
    
    # التحقق من أن dataloader يمكنه إرجاع دفعة واحدة على الأقل
    batch = next(iter(train_loader))
    assert batch is not None
    assert isinstance(batch, torch.Tensor)
    assert batch.shape[0] == dummy_config.dataloader.batch_size
    assert batch.shape[1] == dummy_config.dataset.num_channels
    assert batch.shape[2] == dummy_config.dataset.image_size
    assert batch.shape[3] == dummy_config.dataset.image_size

