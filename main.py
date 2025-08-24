#!/usr/bin/env python3
"""
Main entry point for Alzheimer's Dataset Image Generation.

This script demonstrates how to use the structured image generation system
to create synthetic brain scan images for Alzheimer's research.
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.generators.alzheimer_generator import AlzheimerGenerator
from src.enhancers.gfpgan_enhancer import GFPGANEnhancer
from src.utils.config import load_config


def main():
    """Main function for Alzheimer's image generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic Alzheimer's brain scan images using DCGAN models"
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["generate", "enhance", "both"],
        default="generate",
        help="Operation mode: generate images, enhance existing images, or both (default: generate)"
    )
    
    parser.add_argument(
        "--class-name",
        type=str,
        help="Generate images for specific class only (optional)"
    )
    
    parser.add_argument(
        "--num-images",
        type=int,
        help="Override number of images to generate (optional)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for generation (default: 32)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use: cpu or cuda (default: cpu)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Override output directory from config (optional)"
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        print("Loading configuration...")
        config = load_config(args.config)
        
        # Override device if specified
        if args.device != "cpu":
            config.config['generation_settings']['device'] = args.device
        
        # Override output directory if specified
        if args.output_dir:
            config.config['generation_settings']['output_dir'] = args.output_dir
        
        # Validate configuration
        if not config.validate():
            print("❌ Configuration validation failed!")
            return 1
        
        # Print configuration summary
        config.print_summary()
        
        if args.mode in ["generate", "both"]:
            print("\n" + "="*60)
            print("STARTING IMAGE GENERATION")
            print("="*60)
            
            # Initialize generator
            generator = AlzheimerGenerator(args.config)
            
            # Generate images
            if args.class_name:
                # Generate for specific class only
                if args.class_name not in generator.models:
                    print(f"❌ No model available for class: {args.class_name}")
                    return 1
                
                num_images = args.num_images or config.get_generation_counts().get(args.class_name, 100)
                print(f"\nGenerating {num_images} images for class: {args.class_name}")
                
                images, file_paths = generator.generate_class_images(
                    class_name=args.class_name,
                    num_images=num_images,
                    batch_size=args.batch_size
                )
                
                print(f"✓ Generated {len(file_paths)} images for {args.class_name}")
                
            else:
                # Generate for all classes
                generation_counts = config.get_generation_counts()
                if args.num_images:
                    # Override all class counts
                    generation_counts = {k: args.num_images for k in generation_counts.keys()}
                
                results = generator.generate_all_classes(
                    generation_counts=generation_counts,
                    batch_size=args.batch_size
                )
                
                print(f"✓ Generation completed for all classes")
        
        if args.mode in ["enhance", "both"]:
            print("\n" + "="*60)
            print("STARTING IMAGE ENHANCEMENT")
            print("="*60)
            
            try:
                # Initialize enhancer
                enhancer = GFPGANEnhancer(
                    device=args.device,
                    target_size=tuple(config.get_enhancement_settings().get('target_size', [224, 224]))
                )
                
                # Get output directory
                output_dir = args.output_dir or config.get_generation_settings().get('output_dir', 'generated_images')
                
                # Process each class
                class_names = config.get_generation_counts().keys()
                
                for class_name in class_names:
                    class_dir = os.path.join(output_dir, class_name, "raw")
                    if os.path.exists(class_dir):
                        print(f"\nEnhancing images for class: {class_name}")
                        results = enhancer.process_category(class_dir, "_enhanced")
                        print(f"✓ Enhanced {len(results)} images for {class_name}")
                    else:
                        print(f"⚠ No raw images found for class: {class_name}")
                
                print("✓ Image enhancement completed")
                
            except ImportError as e:
                print(f"⚠ Image enhancement skipped: {e}")
                print("  Install GFPGAN to enable image enhancement")
            except Exception as e:
                print(f"❌ Error during image enhancement: {e}")
        
        print("\n🎉 All operations completed successfully!")
        print(f"Output directory: {args.output_dir or config.get_generation_settings().get('output_dir', 'generated_images')}")
        
        return 0
        
    except FileNotFoundError as e:
        print(f"❌ Configuration file not found: {e}")
        return 1
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
