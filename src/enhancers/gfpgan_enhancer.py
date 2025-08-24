"""
GFPGAN-based image enhancement for Alzheimer's brain scan images.
"""

import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import requests
from tqdm import tqdm
import time

# Add GFPGAN to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..', '..', 'gfpgan'))

try:
    from gfpgan import GFPGANer
    GFPGAN_AVAILABLE = True
except ImportError:
    print("Warning: GFPGAN not available. Image enhancement will be disabled.")
    GFPGAN_AVAILABLE = False


class GFPGANEnhancer:
    """
    GFPGAN-based image enhancement for improving generated Alzheimer's images.
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 device: str = 'cpu',
                 target_size: Tuple[int, int] = (224, 224),
                 upscale_factor: int = 1):
        """
        Initialize the GFPGAN enhancer.
        
        Args:
            model_path (str): Path to GFPGAN model weights
            device (str): Device to use for enhancement
            target_size (Tuple[int, int]): Target size for output images
            upscale_factor (int): Upscaling factor
        """
        self.device = device
        self.target_size = target_size
        self.upscale_factor = upscale_factor
        
        if not GFPGAN_AVAILABLE:
            raise ImportError("GFPGAN is not available. Please install it first.")
        
        # Set up model path
        if model_path is None:
            model_path = self._get_default_model_path()
        
        self.model_path = model_path
        self.restorer = None
        
        # Initialize the model
        self._initialize_model()
    
    def _get_default_model_path(self) -> str:
        """Get the default GFPGAN model path."""
        weights_dir = os.path.join(current_dir, '..', '..', 'gfpgan', 'weights')
        os.makedirs(weights_dir, exist_ok=True)
        
        model_path = os.path.join(weights_dir, 'GFPGANv1.4.pth')
        return model_path
    
    def _initialize_model(self):
        """Initialize the GFPGAN model."""
        if not os.path.exists(self.model_path):
            print(f"GFPGAN model not found at {self.model_path}")
            print("Downloading GFPGAN model weights...")
            self._download_model()
        
        try:
            self.restorer = GFPGANer(
                model_path=self.model_path,
                upscale=self.upscale_factor,
                arch='clean',
                channel_multiplier=2,
                device=self.device
            )
            print(f"✓ GFPGAN model initialized successfully on {self.device}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize GFPGAN model: {e}")
    
    def _download_model(self):
        """Download GFPGAN model weights."""
        url = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
        
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(self.model_path, 'wb') as f, tqdm(
                desc="Downloading GFPGAN model",
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                for data in response.iter_content(chunk_size=1024):
                    size = f.write(data)
                    pbar.update(size)
            
            print("✓ GFPGAN model downloaded successfully!")
            
        except Exception as e:
            raise RuntimeError(f"Failed to download GFPGAN model: {e}")
    
    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size while maintaining aspect ratio.
        
        Args:
            image (np.ndarray): Input image in BGR format
            
        Returns:
            Resized image in BGR format
        """
        # Convert to PIL Image
        if isinstance(image, np.ndarray):
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(image_rgb)
        else:
            image_pil = image
        
        # Calculate aspect ratio
        width, height = image_pil.size
        aspect_ratio = width / height
        
        # Calculate new dimensions
        if aspect_ratio > 1:
            new_width = self.target_size[0]
            new_height = int(self.target_size[0] / aspect_ratio)
        else:
            new_height = self.target_size[1]
            new_width = int(self.target_size[1] * aspect_ratio)
        
        # Resize image
        resized = image_pil.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Create new image with padding
        new_image = Image.new('RGB', self.target_size, (0, 0, 0))
        paste_x = (self.target_size[0] - new_width) // 2
        paste_y = (self.target_size[1] - new_height) // 2
        new_image.paste(resized, (paste_x, paste_y))
        
        # Convert back to numpy array in BGR format
        return cv2.cvtColor(np.array(new_image), cv2.COLOR_RGB2BGR)
    
    def enhance_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Enhance a single image using GFPGAN.
        
        Args:
            image_path (str): Path to input image
            
        Returns:
            Enhanced image or None if enhancement failed
        """
        try:
            # Read image
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                print(f"Failed to read image: {image_path}")
                return None
            
            # Resize image to target size
            img = self.resize_image(img)
            
            # Enhance image
            _, _, output = self.restorer.enhance(
                img, 
                has_aligned=False, 
                only_center_face=False, 
                paste_back=True
            )
            
            return output
            
        except Exception as e:
            print(f"Error enhancing image {image_path}: {str(e)}")
            return None
    
    def enhance_batch(self, 
                     image_paths: List[str], 
                     output_dir: str,
                     show_progress: bool = True) -> Dict[str, str]:
        """
        Enhance a batch of images.
        
        Args:
            image_paths (List[str]): List of input image paths
            output_dir (str): Output directory for enhanced images
            show_progress (bool): Whether to show progress bar
            
        Returns:
            Dictionary mapping input paths to output paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        results = {}
        total_images = len(image_paths)
        
        if show_progress:
            iterator = tqdm(image_paths, desc="Enhancing images")
        else:
            iterator = image_paths
        
        for img_path in iterator:
            # Generate output filename
            input_filename = os.path.basename(img_path)
            output_filename = f"enhanced_{input_filename}"
            output_path = os.path.join(output_dir, output_filename)
            
            # Skip if enhanced image already exists
            if os.path.exists(output_path):
                results[img_path] = output_path
                continue
            
            # Enhance image
            enhanced_img = self.enhance_image(img_path)
            
            if enhanced_img is not None:
                # Save enhanced image
                cv2.imwrite(output_path, enhanced_img)
                results[img_path] = output_path
            else:
                print(f"Failed to enhance image: {img_path}")
        
        print(f"✓ Enhanced {len(results)} out of {total_images} images")
        return results
    
    def process_category(self, 
                        category_folder: str, 
                        output_suffix: str = "_enhanced") -> Dict[str, str]:
        """
        Process all images in a category folder.
        
        Args:
            category_folder (str): Path to category folder
            output_suffix (str): Suffix for output folder
            
        Returns:
            Dictionary mapping input paths to output paths
        """
        if not os.path.exists(category_folder):
            raise FileNotFoundError(f"Category folder not found: {category_folder}")
        
        # Create output folder
        output_folder = f"{category_folder}{output_suffix}"
        
        # Get all image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(Path(category_folder).glob(f"*{ext}"))
            image_files.extend(Path(category_folder).glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"No image files found in {category_folder}")
            return {}
        
        print(f"Found {len(image_files)} images in {category_folder}")
        
        # Enhance all images
        return self.enhance_batch(
            image_paths=[str(f) for f in image_files],
            output_dir=output_folder
        )
    
    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about the GFPGAN model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            'model_path': self.model_path,
            'device': self.device,
            'target_size': self.target_size,
            'upscale_factor': self.upscale_factor,
            'model_available': self.restorer is not None
        }


def main():
    """Main function to demonstrate the enhancer."""
    try:
        # Initialize enhancer
        enhancer = GFPGANEnhancer()
        
        # Print model information
        print("GFPGAN Enhancer Information:")
        for key, value in enhancer.get_model_info().items():
            print(f"  {key}: {value}")
        
        # Example: Process a category folder
        categories = ['Very_Mild_Demented', 'Moderate_Demented', 'Mild_Demented']
        
        for category in categories:
            if os.path.exists(category):
                print(f"\nProcessing category: {category}")
                results = enhancer.process_category(category)
                print(f"Enhanced {len(results)} images for {category}")
            else:
                print(f"Category folder not found: {category}")
        
        print("\n🎉 Enhancement completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during enhancement: {e}")
        raise


if __name__ == "__main__":
    main()
