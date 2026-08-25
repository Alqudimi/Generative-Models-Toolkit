from collections import Counter
from copy import deepcopy

import torch
from generative_platform.datasets.data_manager import DataManager
from PIL import Image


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


def test_split_data_preserves_class_distribution(dummy_config, tmp_path):
    """Each sufficiently represented class should appear in every split."""
    config = deepcopy(dummy_config)
    config.dataset.root_path = str(tmp_path)
    config.dataset.validation_split = 0.2
    config.dataset.test_split = 0.2

    for class_name in ("class_a", "class_b", "class_c"):
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        for index in range(10):
            image = Image.new("RGB", (8, 8), color=(index, index, index))
            image.save(class_dir / f"image_{index}.png")

    data_manager = DataManager(config)

    assert Counter(data_manager.train_labels) == Counter({0: 6, 1: 6, 2: 6})
    assert Counter(data_manager.val_labels) == Counter({0: 2, 1: 2, 2: 2})
    assert Counter(data_manager.test_labels) == Counter({0: 2, 1: 2, 2: 2})
    assert set(data_manager.train_paths).isdisjoint(data_manager.val_paths)
    assert set(data_manager.train_paths).isdisjoint(data_manager.test_paths)
    assert set(data_manager.val_paths).isdisjoint(data_manager.test_paths)
