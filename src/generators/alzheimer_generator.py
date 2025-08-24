"""
Main Alzheimer's image generator for creating synthetic brain scan images.
"""

import os
import time
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from src.models.generator import load_generator
from src.utils.config import Config
from src.utils.image_utils import (
    save_images, 
    create_image_grid, 
    display_grid, 
    save_metadata,
    organize_output_by_class,
    calculate_image_stats
)


class AlzheimerGenerator:
    """
    Main class for generating Alzheimer's dataset images using pre-trained DCGAN models.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the Alzheimer's generator.
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = Config(config_path)
        self.device = self.config.get_generation_settings().get('device', 'cpu')
        self.output_dir = self.config.get_generation_settings().get('output_dir', 'generated_images')
        
        # Validate configuration
        if not self.config.validate():
            raise ValueError("Invalid configuration file")
        
        # Load models for each class
        self.models = self._load_models()
        
        # Create output directory structure
        self._setup_output_directories()
        
        print(f"AlzheimerGenerator initialized with device: {self.device}")
        print(f"Output directory: {self.output_dir}")
    
    def _load_models(self) -> Dict[str, torch.nn.Module]:
        """
        Load pre-trained generator models for each class.
        
        Returns:
            Dictionary mapping class names to loaded models
        """
        models = {}
        model_paths = self.config.get_model_paths()
        model_config = self.config.get_model_config()
        
        print("Loading pre-trained models...")
        
        for class_name, model_path in model_paths.items():
            if os.path.exists(model_path):
                try:
                    print(f"Loading model for {class_name} from {model_path}")
                    model = load_generator(
                        model_path=model_path,
                        device=self.device,
                        **model_config
                    )
                    models[class_name] = model
                    print(f"✓ Successfully loaded {class_name} model")
                except Exception as e:
                    print(f"✗ Failed to load {class_name} model: {e}")
            else:
                print(f"⚠ Model file not found for {class_name}: {model_path}")
        
        if not models:
            raise RuntimeError("No models could be loaded. Please check your model paths.")
        
        return models
    
    def _setup_output_directories(self):
        """Create organized output directory structure."""
        class_names = list(self.models.keys())
        organize_output_by_class(self.output_dir, class_names)
        
        # Create additional directories
        os.makedirs(os.path.join(self.output_dir, "metadata"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "grids"), exist_ok=True)
    
    def generate_class_images(self, 
                            class_name: str, 
                            num_images: int,
                            batch_size: int = 32,
                            show_progress: bool = True) -> Tuple[torch.Tensor, List[str]]:
        """
        Generate images for a specific class.
        
        Args:
            class_name (str): Name of the class to generate images for
            num_images (int): Number of images to generate
            batch_size (int): Batch size for generation
            show_progress (bool): Whether to show progress bar
            
        Returns:
            Tuple of (generated_images, saved_file_paths)
        """
        if class_name not in self.models:
            raise ValueError(f"No model available for class: {class_name}")
        
        model = self.models[class_name]
        model.eval()
        
        print(f"\nGenerating {num_images} images for class: {class_name}")
        
        all_images = []
        saved_paths = []
        
        # Calculate number of batches
        num_batches = (num_images + batch_size - 1) // batch_size
        
        iterator = tqdm(range(num_batches), desc=f"Generating {class_name}") if show_progress else range(num_batches)
        
        for batch_idx in iterator:
            # Calculate actual batch size for this iteration
            current_batch_size = min(batch_size, num_images - batch_idx * batch_size)
            
            # Generate images
            with torch.no_grad():
                noise = torch.randn(current_batch_size, 
                                  self.config.get('model.latent_dim', 100), 
                                  1, 1, 
                                  device=self.device)
                fake_images = model(noise).detach().cpu()
            
            all_images.append(fake_images)
            
            # Save images
            start_idx = batch_idx * batch_size
            class_output_dir = os.path.join(self.output_dir, class_name, "raw")
            
            batch_paths = save_images(
                images=fake_images,
                output_dir=class_output_dir,
                class_name=class_name,
                start_idx=start_idx,
                save_format=self.config.get_generation_settings().get('save_format', 'png'),
                quality=self.config.get_output_settings().get('quality', 95)
            )
            
            saved_paths.extend(batch_paths)
            
            if show_progress:
                iterator.set_postfix({
                    'Generated': len(saved_paths),
                    'Remaining': num_images - len(saved_paths)
                })
        
        # Concatenate all generated images
        all_images = torch.cat(all_images, dim=0)
        
        print(f"✓ Generated {len(saved_paths)} images for {class_name}")
        return all_images, saved_paths
    
    def generate_all_classes(self, 
                           generation_counts: Optional[Dict[str, int]] = None,
                           batch_size: int = 32,
                           create_grids: bool = True) -> Dict[str, Dict]:
        """
        Generate images for all classes according to configuration.
        
        Args:
            generation_counts (Dict[str, int]): Override generation counts from config
            batch_size (int): Batch size for generation
            create_grids (bool): Whether to create and save image grids
            
        Returns:
            Dictionary containing generation results for each class
        """
        if generation_counts is None:
            generation_counts = self.config.get_generation_counts()
        
        results = {}
        total_start_time = time.time()
        
        print("=" * 60)
        print("STARTING ALZHEIMER'S IMAGE GENERATION")
        print("=" * 60)
        
        for class_name, num_images in generation_counts.items():
            if class_name not in self.models:
                print(f"⚠ Skipping {class_name}: No model available")
                continue
            
            print(f"\n{'='*20} {class_name} {'='*20}")
            class_start_time = time.time()
            
            try:
                # Generate images for this class
                images, file_paths = self.generate_class_images(
                    class_name=class_name,
                    num_images=num_images,
                    batch_size=batch_size
                )
                
                # Create and save grid if requested
                if create_grids and self.config.get_generation_settings().get('create_grid', True):
                    grid_size = self.config.get_generation_settings().get('grid_size', 8)
                    grid = create_image_grid(images, grid_size=grid_size)
                    
                    # Save grid
                    grid_filename = f"{class_name}_grid.png"
                    grid_path = os.path.join(self.output_dir, "grids", grid_filename)
                    display_grid(grid, title=f"{class_name} Generated Images", save_path=grid_path)
                
                # Calculate statistics
                stats = calculate_image_stats(images)
                
                # Store results
                class_time = time.time() - class_start_time
                results[class_name] = {
                    'num_images': num_images,
                    'generated_images': images,
                    'file_paths': file_paths,
                    'statistics': stats,
                    'generation_time': class_time,
                    'images_per_second': num_images / class_time
                }
                
                print(f"✓ {class_name}: {num_images} images generated in {class_time:.2f}s")
                print(f"  Speed: {num_images / class_time:.2f} images/second")
                
            except Exception as e:
                print(f"✗ Error generating images for {class_name}: {e}")
                results[class_name] = {
                    'error': str(e),
                    'num_images': num_images
                }
        
        # Save metadata
        total_time = time.time() - total_start_time
        metadata = {
            'generation_summary': {
                'total_time': total_time,
                'total_images': sum(generation_counts.values()),
                'classes_processed': list(results.keys()),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            },
            'class_results': results,
            'configuration': {
                'generation_counts': generation_counts,
                'model_config': self.config.get_model_config(),
                'generation_settings': self.config.get_generation_settings()
            }
        }
        
        metadata_path = os.path.join(self.output_dir, "metadata", "generation_metadata.json")
        save_metadata(metadata, os.path.dirname(metadata_path), os.path.basename(metadata_path))
        
        # Print final summary
        self._print_generation_summary(results, total_time)
        
        return results
    
    def _print_generation_summary(self, results: Dict, total_time: float):
        """Print a summary of the generation process."""
        print("\n" + "=" * 60)
        print("GENERATION SUMMARY")
        print("=" * 60)
        
        successful_classes = [k for k, v in results.items() if 'error' not in v]
        failed_classes = [k for k, v in results.items() if 'error' in v]
        
        total_generated = sum(
            v.get('num_images', 0) for k, v in results.items() 
            if 'error' not in v
        )
        
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Total images generated: {total_generated}")
        print(f"Successful classes: {len(successful_classes)}")
        print(f"Failed classes: {len(failed_classes)}")
        
        if successful_classes:
            print(f"\nSuccessful generations:")
            for class_name in successful_classes:
                result = results[class_name]
                print(f"  {class_name}: {result['num_images']} images in {result['generation_time']:.2f}s")
        
        if failed_classes:
            print(f"\nFailed generations:")
            for class_name in failed_classes:
                result = results[class_name]
                print(f"  {class_name}: {result['error']}")
        
        print(f"\nOutput directory: {self.output_dir}")
        print("=" * 60)
    
    def get_model_info(self) -> Dict[str, Dict]:
        """
        Get information about loaded models.
        
        Returns:
            Dictionary containing model information
        """
        model_info = {}
        
        for class_name, model in self.models.items():
            model_info[class_name] = {
                'model_type': type(model).__name__,
                'parameters': sum(p.numel() for p in model.parameters()),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'device': next(model.parameters()).device,
                'model_path': self.config.get_model_paths().get(class_name, 'Unknown')
            }
        
        return model_info


def main():
    """Main function to run the generator."""
    try:
        # Initialize generator
        generator = AlzheimerGenerator()
        
        # Print configuration summary
        generator.config.print_summary()
        
        # Print model information
        print("\nModel Information:")
        model_info = generator.get_model_info()
        for class_name, info in model_info.items():
            print(f"  {class_name}: {info['parameters']:,} parameters on {info['device']}")
        
        # Generate images for all classes
        results = generator.generate_all_classes()
        
        print("\n🎉 Generation completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during generation: {e}")
        raise


if __name__ == "__main__":
    main()
