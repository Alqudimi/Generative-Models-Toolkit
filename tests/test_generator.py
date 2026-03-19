
import pytest
import torch
import os
import shutil
from generative_platform.generation.generator import ImageGenerator
from generative_platform.models.vae import BaseVAE

@pytest.fixture
def setup_generator(dummy_config, device):
    # إعداد نموذج وهمي
    model = BaseVAE(in_channels=dummy_config.dataset.num_channels, latent_dim=dummy_config.model.latent_dim, hidden_dims=dummy_config.model.hidden_dims, input_size=dummy_config.dataset.image_size).to(device)
    output_dir = os.path.join(dummy_config.output_dir, dummy_config.experiment_name, "generated_images")
    os.makedirs(output_dir, exist_ok=True)
    generator = ImageGenerator(model, device, output_dir)
    yield generator
    # تنظيف بعد الاختبار
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

def test_image_generator_init(setup_generator):
    generator = setup_generator
    assert isinstance(generator, ImageGenerator)
    assert os.path.exists(generator.output_dir)

def test_generate_samples(setup_generator, dummy_config):
    generator = setup_generator
    num_samples = dummy_config.generation.num_samples
    filename = "test_samples.png"
    generator.generate_samples(num_samples=num_samples, filename=filename)
    
    # التحقق من حفظ ملف الصور
    assert os.path.exists(os.path.join(generator.output_dir, filename))

def test_reconstruct_images(setup_generator, dummy_images):
    generator = setup_generator
    filename = "test_reconstruction.png"
    generator.reconstruct_images(dummy_images, filename=filename)
    
    # التحقق من حفظ ملف الصور المعاد بناؤها
    assert os.path.exists(os.path.join(generator.output_dir, filename))
