
import pytest
import torch
from generative_platform.models.losses import VAELoss

def test_vae_loss_init():
    loss_fn = VAELoss()
    assert isinstance(loss_fn, VAELoss)

def test_vae_loss_calculation(dummy_images, dummy_config, device):
    loss_fn = VAELoss(recon_loss_type="mse", beta=dummy_config.model.beta)
    
    # إنشاء مخرجات وهمية للنموذج
    recon_x = torch.randn_like(dummy_images).to(device)
    x = dummy_images
    mu = torch.randn(dummy_images.shape[0], dummy_config.model.latent_dim).to(device)
    log_var = torch.randn(dummy_images.shape[0], dummy_config.model.latent_dim).to(device)
    
    losses = loss_fn(recon_x, x, mu, log_var)
    
    assert "loss" in losses
    assert "recon_loss" in losses
    assert "kl_loss" in losses
    assert isinstance(losses["loss"], torch.Tensor)
    assert isinstance(losses["recon_loss"], torch.Tensor)
    assert isinstance(losses["kl_loss"], torch.Tensor)
    assert losses["loss"].item() >= 0
    assert losses["recon_loss"].item() >= 0
    assert losses["kl_loss"].item() >= 0

def test_vae_loss_beta_effect(dummy_images, dummy_config, device):
    # اختبار تأثير معامل بيتا على خسارة KL
    recon_x = torch.randn_like(dummy_images).to(device)
    x = dummy_images
    mu = torch.randn(dummy_images.shape[0], dummy_config.model.latent_dim).to(device)
    log_var = torch.randn(dummy_images.shape[0], dummy_config.model.latent_dim).to(device)

    loss_fn_beta_1 = VAELoss(recon_loss_type="mse", beta=1.0)
    losses_beta_1 = loss_fn_beta_1(recon_x, x, mu, log_var)

    loss_fn_beta_2 = VAELoss(recon_loss_type="mse", beta=2.0)
    losses_beta_2 = loss_fn_beta_2(recon_x, x, mu, log_var)

    # خسارة KL مع بيتا 2.0 يجب أن تكون ضعف خسارة KL مع بيتا 1.0 (تقريباً)
    assert losses_beta_2["kl_loss"].item() == pytest.approx(losses_beta_1["kl_loss"].item() * 2, rel=1e-3)

