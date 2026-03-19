
import pytest
import torch
import numpy as np
from generative_platform.evaluation.metrics import MetricsCalculator, EvaluationMetrics

@pytest.fixture
def metrics_calculator(device):
    return MetricsCalculator(device)

@pytest.fixture
def evaluation_metrics(device):
    return EvaluationMetrics(device)

@pytest.fixture
def dummy_images_for_metrics(dummy_config, device):
    # FID و IS يتطلبان صور بحجم 299x299
    batch_size = dummy_config.dataloader.batch_size
    num_channels = dummy_config.dataset.num_channels
    return torch.randn(batch_size, num_channels, 299, 299).to(device)

def test_metrics_calculator_init(metrics_calculator):
    assert metrics_calculator is not None
    assert metrics_calculator.inception_model is not None

def test_calculate_mse(metrics_calculator, dummy_images_for_metrics):
    real_images = dummy_images_for_metrics
    generated_images = dummy_images_for_metrics + 0.1 * torch.randn_like(dummy_images_for_metrics)
    mse = metrics_calculator.calculate_mse(real_images, generated_images)
    assert isinstance(mse, float)
    assert mse >= 0

def test_calculate_psnr(metrics_calculator, dummy_images_for_metrics):
    real_images = dummy_images_for_metrics
    generated_images = dummy_images_for_metrics + 0.1 * torch.randn_like(dummy_images_for_metrics)
    psnr = metrics_calculator.calculate_psnr(real_images, generated_images)
    assert isinstance(psnr, float)
    assert psnr > 0 # PSNR يجب أن يكون إيجابياً للصور المتشابهة

def test_calculate_ssim(metrics_calculator, dummy_images_for_metrics):
    real_images = dummy_images_for_metrics
    generated_images = dummy_images_for_metrics + 0.1 * torch.randn_like(dummy_images_for_metrics)
    ssim = metrics_calculator.calculate_ssim(real_images, generated_images)
    assert isinstance(ssim, float)
    assert -1 <= ssim <= 1

# اختبارات FID و IS قد تكون بطيئة وتتطلب نموذج Inception V3
# سنقوم باختبارها بشكل مبسط للتأكد من عدم وجود أخطاء في التنفيذ

def test_calculate_fid(metrics_calculator, dummy_images_for_metrics):
    real_images = dummy_images_for_metrics
    generated_images = dummy_images_for_metrics + 0.1 * torch.randn_like(dummy_images_for_metrics)
    fid = metrics_calculator.calculate_fid(real_images, generated_images)
    assert isinstance(fid, float)
    assert fid >= 0

def test_calculate_inception_score(metrics_calculator, dummy_images_for_metrics):
    is_mean, is_std = metrics_calculator.calculate_inception_score(dummy_images_for_metrics)
    assert isinstance(is_mean, float)
    assert isinstance(is_std, float)
    assert is_mean > 0

def test_evaluation_metrics_evaluate(evaluation_metrics, dummy_images_for_metrics):
    real_images = dummy_images_for_metrics
    generated_images = dummy_images_for_metrics + 0.1 * torch.randn_like(dummy_images_for_metrics)
    results = evaluation_metrics.evaluate(real_images, generated_images, metrics=['mse', 'psnr', 'fid', 'is'])
    
    assert 'mse' in results
    assert 'psnr' in results
    assert 'fid' in results
    assert 'is_mean' in results
    assert 'is_std' in results
    
    assert isinstance(results['mse'], float)
    assert isinstance(results['psnr'], float)
    assert isinstance(results['fid'], float)
    assert isinstance(results['is_mean'], float)
    assert isinstance(results['is_std'], float)

def test_evaluation_metrics_log_metrics(evaluation_metrics, caplog):
    with caplog.at_level(10):
        evaluation_metrics.log_metrics(epoch=1, metrics={'mse': 0.01, 'psnr': 20.0})
        assert "Epoch 1: {'mse': 0.01, 'psnr': 20.0}" in caplog.text
        assert 1 in evaluation_metrics.metrics_history
        assert evaluation_metrics.metrics_history[1]['mse'] == 0.01
