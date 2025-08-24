# Model Files

This directory contains the pre-trained PyTorch models for Alzheimer's image generation.

## Model Descriptions

### DCGAN Models (`.pth` files)
- **`NonDemented.pth`** (13.7 MB) - DCGAN generator for non-demented brain scan images
- **`VeryMildDemented.pth`** (13.7 MB) - DCGAN generator for very mild demented brain scan images
- **`mild_demented.pth`** (13.7 MB) - DCGAN generator for mild demented brain scan images
- **`ModerateDemented.pth`** (13.7 MB) - DCGAN generator for moderate demented brain scan images

### Additional Models (`.pt` files)
- **`alzheimer.pt`** (9.3 MB) - Additional Alzheimer's classification/detection model

## Usage

These models are automatically loaded by the `AlzheimerGenerator` class based on the configuration in `config.yaml`. The system will:

1. Load the appropriate DCGAN model for each class
2. Generate synthetic brain scan images using the loaded models
3. Create organized output with proper class labeling

## Model Architecture

All DCGAN models use the same architecture:
- **Input**: 100-dimensional latent vector
- **Output**: 64x64x3 RGB brain scan images
- **Activation**: Tanh activation for final output layer
- **Normalization**: Batch normalization throughout

## Notes

- Models are pre-trained on Alzheimer's brain scan datasets
- Generated images maintain the visual characteristics of the training data
- Models are optimized for 64x64 pixel resolution
- All models are compatible with CPU and GPU inference
