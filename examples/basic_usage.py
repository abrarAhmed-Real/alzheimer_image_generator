#!/usr/bin/env python3
"""
Basic usage example for Alzheimer's image generation.

This script demonstrates the basic functionality of the image generation system.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from generators.alzheimer_generator import AlzheimerGenerator
from enhancers.gfpgan_enhancer import GFPGANEnhancer
from utils.config import load_config


def example_basic_generation():
    """Example of basic image generation."""
    print("=" * 60)
    print("EXAMPLE: Basic Image Generation")
    print("=" * 60)
    
    try:
        # Load configuration
        config = load_config("config.yaml")
        
        # Initialize generator
        generator = AlzheimerGenerator("config.yaml")
        
        # Generate images for a specific class
        print("\nGenerating 10 images for NonDemented class...")
        images, file_paths = generator.generate_class_images(
            class_name="NonDemented",
            num_images=10,
            batch_size=5
        )
        
        print(f"✓ Generated {len(file_paths)} images")
        print(f"Image shape: {images.shape}")
        
        # Show model information
        print("\nModel Information:")
        model_info = generator.get_model_info()
        for class_name, info in model_info.items():
            print(f"  {class_name}: {info['parameters']:,} parameters")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def example_custom_generation():
    """Example of custom generation counts."""
    print("\n" + "=" * 60)
    print("EXAMPLE: Custom Generation Counts")
    print("=" * 60)
    
    try:
        # Initialize generator
        generator = AlzheimerGenerator("config.yaml")
        
        # Custom generation counts
        custom_counts = {
            "NonDemented": 5,
            "VeryMildDemented": 5,
            "MildDemented": 5,
            "ModerateDemented": 5
        }
        
        print(f"Generating images with custom counts: {custom_counts}")
        
        # Generate images for all classes with custom counts
        results = generator.generate_all_classes(
            generation_counts=custom_counts,
            batch_size=5,
            create_grids=True
        )
        
        print("✓ Custom generation completed")
        
        # Print results summary
        for class_name, result in results.items():
            if 'error' not in result:
                print(f"  {class_name}: {result['num_images']} images in {result['generation_time']:.2f}s")
            else:
                print(f"  {class_name}: Error - {result['error']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def example_image_enhancement():
    """Example of image enhancement."""
    print("\n" + "=" * 60)
    print("EXAMPLE: Image Enhancement")
    print("=" * 60)
    
    try:
        # Initialize enhancer
        enhancer = GFPGANEnhancer(device="cpu")
        
        print("GFPGAN Enhancer initialized successfully")
        
        # Show enhancer information
        enhancer_info = enhancer.get_model_info()
        print("\nEnhancer Information:")
        for key, value in enhancer_info.items():
            print(f"  {key}: {value}")
        
        # Example: enhance a single image if it exists
        test_image = "image_1.png"
        if os.path.exists(test_image):
            print(f"\nEnhancing test image: {test_image}")
            enhanced = enhancer.enhance_image(test_image)
            if enhanced is not None:
                print("✓ Image enhanced successfully")
            else:
                print("✗ Image enhancement failed")
        else:
            print(f"Test image not found: {test_image}")
        
    except ImportError as e:
        print(f"⚠ GFPGAN not available: {e}")
        print("  Install GFPGAN to enable image enhancement")
    except Exception as e:
        print(f"❌ Error: {e}")


def example_configuration_management():
    """Example of configuration management."""
    print("\n" + "=" * 60)
    print("EXAMPLE: Configuration Management")
    print("=" * 60)
    
    try:
        # Load configuration
        config = load_config("config.yaml")
        
        # Print configuration summary
        config.print_summary()
        
        # Access specific configuration values
        print(f"\nSpecific Configuration Values:")
        print(f"  Device: {config.get('generation_settings.device', 'cpu')}")
        print(f"  Output Directory: {config.get('generation_settings.output_dir', 'generated_images')}")
        print(f"  Image Size: {config.get('model.image_size', 64)}")
        
        # Get generation counts
        generation_counts = config.get_generation_counts()
        print(f"\nGeneration Counts:")
        for class_name, count in generation_counts.items():
            print(f"  {class_name}: {count}")
        
        # Validate configuration
        is_valid = config.validate()
        print(f"\nConfiguration Valid: {is_valid}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def main():
    """Run all examples."""
    print("🧠 Alzheimer's Image Generation - Examples")
    print("=" * 60)
    
    # Run examples
    example_configuration_management()
    example_basic_generation()
    example_custom_generation()
    example_image_enhancement()
    
    print("\n" + "=" * 60)
    print("🎉 All examples completed!")
    print("=" * 60)
    
    print("\nNext steps:")
    print("1. Edit config.yaml to customize your settings")
    print("2. Run: python main.py --help")
    print("3. Generate images: python main.py")
    print("4. Check the generated_images/ output directory")


if __name__ == "__main__":
    main()
