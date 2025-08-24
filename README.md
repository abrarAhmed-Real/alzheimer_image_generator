# Alzheimer's Dataset Image Generation

A structured and configurable system for generating synthetic brain scan images for Alzheimer's disease research using pre-trained DCGAN models.

## 🧠 Overview

This project provides a comprehensive framework for generating synthetic brain scan images that can be used to augment Alzheimer's disease datasets. The system uses pre-trained Deep Convolutional Generative Adversarial Networks (DCGANs) to generate realistic brain scan images for different stages of Alzheimer's disease.

## ✨ Features

- **Configurable Generation**: YAML-based configuration for easy customization
- **Multi-Class Support**: Generate images for all Alzheimer's stages:
  - NonDemented
  - VeryMildDemented
  - MildDemented
  - ModerateDemented
- **Batch Processing**: Efficient batch generation with progress tracking
- **Image Enhancement**: Optional GFPGAN-based image enhancement
- **Organized Output**: Structured output directories with metadata
- **Flexible Configuration**: Easy to modify generation parameters and counts
- **Cross-Platform**: Works on Windows, macOS, and Linux

## 🏗️ Project Structure

```
alzheimer_image_generator/      # Project root directory
├── .gitignore                  # Git ignore patterns
├── config.yaml                 # Configuration file
├── main.py                     # Main entry point
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── src/                        # Source code
│   ├── models/                 # Model definitions
│   │   └── generator.py        # DCGAN Generator
│   ├── generators/             # Generation logic
│   │   └── alzheimer_generator.py  # Main generator class
│   ├── enhancers/              # Image enhancement
│   │   └── gfpgan_enhancer.py # GFPGAN enhancer
│   └── utils/                  # Utility functions
│       ├── config.py           # Configuration management
│       └── image_utils.py      # Image processing utilities
├── gfpgan/                     # GFPGAN models (optional)
├── *.pth                       # Pre-trained model weights
├── venv/                       # Virtual environment (excluded from git)
└── generated_images/           # Output directory (created after generation)
    ├── NonDemented/
    │   ├── raw/                # Raw generated images
    │   ├── enhanced/           # Enhanced images (if enabled)
    │   └── grids/              # Image grids
    ├── VeryMildDemented/
    ├── MildDemented/
    ├── ModerateDemented/
    ├── metadata/               # Generation metadata
    └── grids/                  # Class overview grids
```

## 📝 Version Control

This project includes a comprehensive `.gitignore` file that excludes:

- **Python artifacts**: `__pycache__/`, `*.pyc`, `*.pyo`, etc.
- **Virtual environments**: `venv/`, `.env`, etc.
- **Generated outputs**: `generated_images/`, `output/`, `results/`
- **Model weights**: `*.pth`, `*.pkl`, `*.h5`, etc. (large files)
- **Temporary files**: `*.tmp`, `temp/`, `tmp/`
- **OS-specific files**: `.DS_Store`, `Thumbs.db`, etc.
- **IDE files**: `.vscode/`, `.idea/`, etc.

**Note**: Model weights and generated images are excluded from version control due to their large size. You'll need to download or generate these separately.

## 🚀 Quick Start

### 1. Configuration

Edit `config.yaml` to customize your generation settings:

```yaml
# Number of images to generate for each class
generation:
  NonDemented: 1000
  VeryMildDemented: 1000
  MildDemented: 1000
  ModerateDemented: 1000

# Model configuration
model:
  image_size: 64
  num_channels: 3
  latent_dim: 100
  # ... more settings
```

### 2. Run Generation

```bash
# Generate images for all classes
python main.py

# Generate images for a specific class
python main.py --class-name NonDemented --num-images 500

# Generate and enhance images
python main.py --mode both

# Use GPU (if available)
python main.py --device cuda

# Custom batch size
python main.py --batch-size 64
```

## ⚙️ Configuration

The `config.yaml` file controls all aspects of the generation process:

### Generation Settings
- **`generation`**: Number of images to generate for each class
- **`model`**: DCGAN model parameters (image size, channels, etc.)
- **`generation_settings`**: Device, output format, grid creation
- **`model_paths`**: Paths to pre-trained model weights
- **`enhancement`**: GFPGAN enhancement settings
- **`output`**: Output organization and quality settings

### Example Configuration

```yaml
generation:
  NonDemented: 2000
  VeryMildDemented: 1500
  MildDemented: 1500
  ModerateDemented: 1000

model:
  image_size: 64
  num_channels: 3
  latent_dim: 100
  generator_features: 64
  discriminator_features: 64

generation_settings:
  device: "cuda"  # Use GPU if available
  batch_size: 128
  output_dir: "my_generated_images"
  create_grid: true
  grid_size: 8
```

## 🔧 Usage Examples

### Basic Generation

```python
from src.generators.alzheimer_generator import AlzheimerGenerator

# Initialize generator
generator = AlzheimerGenerator("config.yaml")

# Generate images for all classes
results = generator.generate_all_classes()

# Generate images for specific class
images, paths = generator.generate_class_images(
    class_name="NonDemented",
    num_images=500
)
```

### Custom Generation Counts

```python
# Override configuration
custom_counts = {
    "NonDemented": 1000,
    "VeryMildDemented": 800,
    "MildDemented": 600,
    "ModerateDemented": 400
}

results = generator.generate_all_classes(generation_counts=custom_counts)
```

### Image Enhancement

```python
from src.enhancers.gfpgan_enhancer import GFPGANEnhancer

# Initialize enhancer
enhancer = GFPGANEnhancer(device="cuda")

# Enhance a batch of images
results = enhancer.enhance_batch(
    image_paths=["image1.png", "image2.png"],
    output_dir="enhanced_images"
)
```

## 📊 Output Structure

The system creates a well-organized output directory:

```
generated_images/
├── NonDemented/
│   ├── raw/                    # Raw generated images
│   │   ├── NonDemented_000000.png
│   │   ├── NonDemented_000001.png
│   │   └── ...
│   ├── enhanced/               # Enhanced images (if enabled)
│   └── grids/                  # Image grids
├── metadata/
│   └── generation_metadata.json # Generation statistics and metadata
└── grids/                      # Class overview grids
```

## 🎯 Command Line Interface

The `main.py` script provides a comprehensive CLI:

```bash
# Show help
python main.py --help

# Generate images only
python main.py --mode generate

# Enhance existing images only
python main.py --mode enhance

# Generate and enhance
python main.py --mode both

# Generate for specific class
python main.py --class-name NonDemented --num-images 500

# Use GPU with custom batch size
python main.py --device cuda --batch-size 64

# Custom output directory
python main.py --output-dir my_images
```

## 🔍 Monitoring and Debugging

### Progress Tracking
- Real-time progress bars for generation and enhancement
- Detailed logging of each step
- Generation speed metrics (images per second)

### Metadata and Statistics
- Comprehensive generation metadata in JSON format
- Image statistics (mean, std, min, max)
- Generation time and performance metrics
- Model information and parameters

### Error Handling
- Graceful handling of missing models
- Detailed error messages and suggestions
- Fallback options for failed operations

## 🛠️ Customization

### Adding New Classes
1. Add class name to `config.yaml`
2. Provide pre-trained model weights
3. Update generation counts

### Modifying Model Architecture
1. Edit `src/models/generator.py`
2. Adjust layer configurations
3. Update model parameters in config

### Custom Image Processing
1. Extend `src/utils/image_utils.py`
2. Add new enhancement methods
3. Integrate with existing pipeline

## 📈 Performance Tips

- **GPU Usage**: Use `--device cuda` for significantly faster generation
- **Batch Size**: Increase batch size for better GPU utilization
- **Memory Management**: Monitor GPU memory usage with large batches
- **Parallel Processing**: Use multiple processes for enhancement tasks

## 🐛 Troubleshooting

### Common Issues

1. **Model Loading Errors**
   - Check model file paths in `config.yaml`
   - Ensure model files exist and are accessible
   - Verify model compatibility with current PyTorch version

2. **Memory Issues**
   - Reduce batch size in configuration
   - Use CPU instead of GPU for large generations
   - Monitor system memory usage

3. **GFPGAN Installation**
   - Install from source: `pip install git+https://github.com/TencentARC/GFPGAN.git`
   - Ensure all dependencies are installed
   - Check CUDA compatibility

4. **Output Directory Issues**
   - Ensure write permissions for output directory
   - Check available disk space
   - Verify path separators for your OS



## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- DCGAN architecture and implementation
- GFPGAN for image enhancement capabilities
- PyTorch community for deep learning tools
- Alzheimer's research community for dataset inspiration

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review the configuration examples
3. Open an issue on GitHub
4. Check the generated metadata for debugging information

---

**Note**: This system is designed for research purposes. Generated images should be used responsibly and in accordance with relevant research ethics guidelines.
