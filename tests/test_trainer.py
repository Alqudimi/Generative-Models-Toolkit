
import pytest
import torch
import os
import shutil
from generative_platform.training.trainer import Trainer
from generative_platform.datasets.data_manager import DataManager
from generative_platform.models.vae import BaseVAE
from generative_platform.models.losses import VAELoss

@pytest.fixture
def setup_trainer(dummy_config, dummy_dataset_path, device):
    # إعداد مدير البيانات
    dm = DataManager(dummy_config)
    train_loader = dm.get_dataloader(is_train=True)
    val_loader = dm.get_dataloader(is_train=False)

    # إعداد النموذج
    model = BaseVAE(in_channels=dummy_config.dataset.num_channels, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size).to(device)

    # إعداد دالة الخسارة
    loss_fn = VAELoss(recon_loss_type="mse", beta=dummy_config.model.beta)

    # إعداد المحسن
    optimizer = torch.optim.Adam(model.parameters(), lr=dummy_config.training.learning_rate)

    # إعداد المدرب
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=None, # لا نستخدم مجدول معدل التعلم في الاختبارات البسيطة
        config=dummy_config,
        device=device
    )
    yield trainer
    # تنظيف بعد الاختبار
    if os.path.exists(trainer.exp_dir):
        shutil.rmtree(trainer.exp_dir)

def test_trainer_init(setup_trainer):
    trainer = setup_trainer
    assert isinstance(trainer, Trainer)
    assert os.path.exists(trainer.exp_dir)
    assert os.path.exists(os.path.join(trainer.exp_dir, "checkpoints"))

def test_trainer_train_step(setup_trainer, dummy_images, dummy_labels):
    trainer = setup_trainer
    # محاكاة خطوة تدريب واحدة
    metrics = trainer._train_step(dummy_images, 0) # 0 هو رقم الحقبة الوهمي
    assert "loss" in metrics
    assert "recon_loss" in metrics
    assert "kl_loss" in metrics
    assert metrics["loss"] >= 0

def test_trainer_val_step(setup_trainer, dummy_images, dummy_labels):
    trainer = setup_trainer
    # محاكاة خطوة تقييم واحدة
    metrics = trainer._val_step(dummy_images, 0) # 0 هو رقم الحقبة الوهمي
    assert "loss" in metrics
    assert "recon_loss" in metrics
    assert "kl_loss" in metrics
    assert metrics["loss"] >= 0

def test_trainer_train(setup_trainer):
    trainer = setup_trainer
    trainer.train()
    # التحقق من حفظ أفضل نموذج
    assert os.path.exists(os.path.join(trainer.exp_dir, "checkpoints", "best_model.pt"))
    # التحقق من حفظ سجل التدريب
    assert os.path.exists(os.path.join(trainer.exp_dir, "training_log.csv"))
