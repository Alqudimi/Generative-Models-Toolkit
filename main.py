import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import os
import logging

from generative_platform.datasets.data_manager import DataManager
from generative_platform.models.vae import BaseVAE
from generative_platform.models.advanced_models import BetaVAE, ConditionalVAE, VQVAE
from generative_platform.models.losses import VAELoss, KLAnnealer
from generative_platform.training.trainer import Trainer
from generative_platform.generation.generator import ImageGenerator

# Copyright (c) 2026 Abdulaziz Alqudimi

log = logging.getLogger(__name__)

@hydra.main(config_path="configs", config_name="base_config", version_base=None)
def main(cfg: DictConfig):
    log.info(OmegaConf.to_yaml(cfg))

    # إعداد الجهاز
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # إعداد مدير البيانات
    data_manager = DataManager(cfg)
    train_loader = data_manager.get_dataloader(is_train=True)
    val_loader = data_manager.get_dataloader(is_train=False)

    # إعداد النموذج
    model_type = cfg.model.type
    if model_type == "VAE":
        model = BaseVAE(
            in_channels=cfg.dataset.num_channels,
            latent_dim=cfg.model.latent_dim,
            hidden_dims=cfg.model.hidden_dims
        )
    elif model_type == "Beta-VAE":
        model = BetaVAE(
            in_channels=cfg.dataset.num_channels,
            latent_dim=cfg.model.latent_dim,
            hidden_dims=cfg.model.hidden_dims,
            beta=cfg.model.beta
        )
    # يمكن إضافة المزيد من النماذج هنا
    else:
        raise ValueError(f"نوع النموذج غير مدعوم: {model_type}")
    
    model.to(device)

    # إعداد دالة الخسارة
    loss_fn = VAELoss(recon_loss_type="mse", beta=cfg.model.beta)

    # إعداد المحسن ومجدول معدل التعلم
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=cfg.training.lr_scheduler.patience, factor=cfg.training.lr_scheduler.factor)

    # إعداد المدرب
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        config=cfg,
        device=device
    )

    # بدء التدريب
    trainer.train()

    # بعد التدريب، يمكننا توليد الصور
    generator = ImageGenerator(model, device, output_dir=os.path.join(trainer.exp_dir, "generated_images"))
    generator.generate_samples(num_samples=cfg.generation.num_samples, filename="final_samples.png")
    # يمكن إضافة المزيد من عمليات التوليد والتحليل هنا

if __name__ == "__main__":
    main()
