
import pytest
import torch
from generative_platform.models.vae import BaseVAE, Encoder, Decoder
from generative_platform.models.advanced_models import BetaVAE, ConditionalVAE, VQVAE, VectorQuantizer

# Test BaseVAE
def test_base_vae_init(dummy_config):
    model = BaseVAE(in_channels=dummy_config.dataset.num_channels, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size)
    assert isinstance(model, BaseVAE)
    assert isinstance(model.encoder, Encoder)
    assert isinstance(model.decoder, Decoder)

def test_base_vae_forward(dummy_config, dummy_images, device):
    model = BaseVAE(in_channels=dummy_config.dataset.num_channels, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size).to(device)
    recon_x, x, mu, log_var = model(dummy_images)
    assert recon_x.shape == dummy_images.shape
    assert mu.shape == (dummy_images.shape[0], dummy_config.model.latent_dim)
    assert log_var.shape == (dummy_images.shape[0], dummy_config.model.latent_dim)

def test_base_vae_sample(dummy_config, device):
    model = BaseVAE(in_channels=dummy_config.dataset.num_channels, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size).to(device)
    samples = model.sample(num_samples=dummy_config.generation.num_samples, device=device)
    assert samples.shape == (dummy_config.generation.num_samples, dummy_config.dataset.num_channels, dummy_config.dataset.image_size, dummy_config.dataset.image_size)

# Test BetaVAE
def test_beta_vae_init(dummy_config):
    model = BetaVAE(in_channels=dummy_config.dataset.num_channels, latent_dim=dummy_config.model.latent_dim, beta=dummy_config.model.beta, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size)
    assert isinstance(model, BetaVAE)
    assert model.beta == dummy_config.model.beta

def test_beta_vae_forward(dummy_config, dummy_images, device):
    model = BetaVAE(in_channels=dummy_config.dataset.num_channels, latent_dim=dummy_config.model.latent_dim, beta=dummy_config.model.beta, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size).to(device)
    recon_x, x, mu, log_var, beta = model(dummy_images)
    assert recon_x.shape == dummy_images.shape
    assert mu.shape == (dummy_images.shape[0], dummy_config.model.latent_dim)
    assert log_var.shape == (dummy_images.shape[0], dummy_config.model.latent_dim)
    assert beta == dummy_config.model.beta

# Test ConditionalVAE
def test_conditional_vae_init(dummy_config):
    model = ConditionalVAE(in_channels=dummy_config.dataset.num_channels, num_classes=dummy_config.model.num_classes, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size)
    assert isinstance(model, ConditionalVAE)
    assert model.num_classes == dummy_config.model.num_classes

def test_conditional_vae_forward(dummy_config, dummy_images, dummy_labels, device):
    model = ConditionalVAE(in_channels=dummy_config.dataset.num_channels, num_classes=dummy_config.model.num_classes, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size).to(device)
    recon_x, x, mu, log_var = model(dummy_images, dummy_labels)
    assert recon_x.shape == dummy_images.shape
    assert mu.shape == (dummy_images.shape[0], dummy_config.model.latent_dim)
    assert log_var.shape == (dummy_images.shape[0], dummy_config.model.latent_dim)

def test_conditional_vae_sample_with_label(dummy_config, device):
    model = ConditionalVAE(in_channels=dummy_config.dataset.num_channels, num_classes=dummy_config.model.num_classes, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size).to(device)
    samples = model.sample_with_label(num_samples=dummy_config.generation.num_samples, label=0, device=device)
    assert samples.shape == (dummy_config.generation.num_samples, dummy_config.dataset.num_channels, dummy_config.dataset.image_size, dummy_config.dataset.image_size)

# Test VectorQuantizer
def test_vector_quantizer_init(dummy_config):
    vq = VectorQuantizer(num_embeddings=dummy_config.model.num_embeddings, embedding_dim=dummy_config.model.embedding_dim, commitment_cost=dummy_config.model.commitment_cost)
    assert isinstance(vq, VectorQuantizer)

def test_vector_quantizer_forward(dummy_config, device):
    vq = VectorQuantizer(num_embeddings=dummy_config.model.num_embeddings, embedding_dim=dummy_config.model.embedding_dim, commitment_cost=dummy_config.model.commitment_cost).to(device)
    inputs = torch.randn(dummy_config.dataloader.batch_size, dummy_config.model.embedding_dim, dummy_config.dataset.image_size // 4, dummy_config.dataset.image_size // 4).to(device) # افتراض أن حجم الإدخال مناسب
    quantized, vq_loss, perplexity, indices = vq(inputs)
    assert quantized.shape == inputs.shape
    assert isinstance(vq_loss, torch.Tensor)
    assert isinstance(perplexity, torch.Tensor)
    assert indices.shape == (inputs.shape[0] * inputs.shape[2] * inputs.shape[3],)

# Test VQVAE
def test_vq_vae_init(dummy_config):
    model = VQVAE(in_channels=dummy_config.dataset.num_channels, embedding_dim=dummy_config.model.embedding_dim, num_embeddings=dummy_config.model.num_embeddings, commitment_cost=dummy_config.model.commitment_cost, input_size=dummy_config.dataset.image_size)
    assert isinstance(model, VQVAE)

def test_vq_vae_forward(dummy_config, dummy_images, device):
    model = VQVAE(in_channels=dummy_config.dataset.num_channels, embedding_dim=dummy_config.model.embedding_dim, num_embeddings=dummy_config.model.num_embeddings, commitment_cost=dummy_config.model.commitment_cost, input_size=dummy_config.dataset.image_size).to(device)
    recon_x, x, vq_loss, perplexity, indices = model(dummy_images)
    assert recon_x.shape == dummy_images.shape
    assert isinstance(vq_loss, torch.Tensor)
    assert isinstance(perplexity, torch.Tensor)
    assert indices.shape == (dummy_images.shape[0] * (dummy_config.dataset.image_size // 4) * (dummy_config.dataset.image_size // 4),)

def test_vq_vae_sample(dummy_config, device):
    model = VQVAE(in_channels=dummy_config.dataset.num_channels, embedding_dim=dummy_config.model.embedding_dim, num_embeddings=dummy_config.model.num_embeddings, commitment_cost=dummy_config.model.commitment_cost, input_size=dummy_config.dataset.image_size).to(device)
    samples = model.sample(num_samples=dummy_config.generation.num_samples, device=device)
    assert samples.shape == (dummy_config.generation.num_samples, dummy_config.dataset.num_channels, dummy_config.dataset.image_size, dummy_config.dataset.image_size)
