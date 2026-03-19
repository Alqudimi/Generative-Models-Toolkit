# Generative Platform

A comprehensive platform for generative models, designed to facilitate the experience of building, training, and evaluating deep learning generative models such as VAEs and VQ-VAEs. The platform provides a flexible and scalable architecture, making it a powerful tool for researchers and developers in the field of artificial intelligence.

## Key Features

*   **Multiple Generative Models:** Built-in support for VAE, Beta-VAE, Conditional VAE, and VQ-VAE.
*   **Flexible Data Management:** A robust system for loading data, splitting it (training/validation/testing), and applying advanced transformations (Data Augmentation).
*   **Advanced Training Engine:** Supports KL Annealing, Early Stopping, and automatic checkpoint saving.
*   **Comprehensive Evaluation:** Includes advanced metrics such as FID (Fréchet Inception Distance), IS (Inception Score), MSE, PSNR, and SSIM to assess the quality of generated models.
*   **Rich Visualization Tools:** Graphs for training curves, latent space distribution, and generated and reconstructed image samples.
*   **Easy Configuration Management:** Uses Hydra for managing complex configurations via YAML files, making it easy to track and reproduce experiments.
*   **Modular Architecture:** A modular design that facilitates adding new models, metrics, or tools.

## Getting Started

### Prerequisites

*   Python 3.8+
*   pip (Python package manager)
*   (Optional) NVIDIA graphics card with CUDA for accelerated training.

### Installation

1.  **Clone the Repository:**

    ```bash
    git clone https://github.com/Alqudimi/Generative-Models-Toolkit.git
    cd Generative-Models-Toolkit
    ```

    (If you have the compressed folder, unzip it and navigate to the project's root folder.)

2.  **Create and Activate Virtual Environment:**

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies:**

    ```bash
    pip install -r Generative-Models-Toolkit/requirements.txt
    ```

    Note: If you plan to use a GPU, please visit the official PyTorch website for correct PyTorch installation instructions with CUDA support.

## Usage

### 1. Data Preparation

Place your images in a folder, and you can use subfolders to represent categories if you are using conditional models. Then update `dataset.root_path` in `Generative-Models-Toolkit/configs/base_config.yaml` to point to your data folder path.

### 2. Training

To train a model, modify the settings file `Generative-Models-Toolkit/configs/base_config.yaml` as needed, then run:

```bash
python Generative-Models-Toolkit/main.py --config-path generative_platform/configs --config-name base_config
```

You can override settings from the command line:

```bash
python Generative-Models-Toolkit/main.py model.type=Beta-VAE training.epochs=100 dataset.root_path=/path/to/your/data
```

### 3. Evaluation

To evaluate a trained model:

```bash
python Generative-Models-Toolkit/scripts/evaluate.py \
    --model_path experiments/default_experiment/checkpoints/best_model.pt \
    --model_type VAE \
    --config Generative-Models-Toolkit/configs/base_config.yaml \
    --output_dir evaluation_results
```

### 4. Inference & Generation

To generate samples or perform interpolation in the latent space:

```bash
python Generative-Models-Toolkit/scripts/inference.py \
    --model_path experiments/default_experiment/checkpoints/best_model.pt \
    --model_type VAE \
    --num_samples 25 \
    --output_dir inference_outputs
```

## Project Structure

```
Generative-Models-Toolkit/
├── configs/                 # Hydra configuration files
│   └── base_config.yaml
├── datasets/                # Data management and loading
│   ├── __init__.py
│   └── data_manager.py
├── evaluation/              # Evaluation metrics and tools
│   ├── __init__.py
│   ├── metrics.py
│   └── evaluator.py
├── generation/              # Image generation tools
│   ├── __init__.py
│   └── generator.py
├── models/                  # Model definitions
│   ├── __init__.py
│   ├── vae.py
│   ├── advanced_models.py
│   └── losses.py
├── scripts/                 # Helper scripts (inference, evaluation)
│   ├── inference.py
│   └── evaluate.py
├── training/                # Training engine
│   ├── __init__.py
│   └── trainer.py
├── utils/                   # Helper tools (visualization)
│   ├── __init__.py
│   └── visualization.py
├── main.py                  # Main entry point for training
├── requirements.txt         # List of dependencies
├── test_system.py           # Test files (needs development)
└── README.md                # This file
└── docs/                    # Documentation folder
    ├── architecture.md
    ├── usage.md
    └── api_reference.md
```

## Documentation

Detailed documentation for each part of the platform can be found in the `docs/` folder:

*   System Architecture
*   Usage Guide
*   API Reference

## Contributing

Contributions are welcome! If you have any suggestions or improvements, please open an Issue or submit a Pull Request.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.

## Acknowledgments

*   PyTorch and the development team.
*   Hydra for configuration management.
*   The scientific community that inspired this project.

---

Copyright (c) 2026 Abdulaziz Alqudimi
