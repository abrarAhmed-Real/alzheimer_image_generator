"""
Image utility functions for Alzheimer's image generation.
"""

import os
import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import json


def save_images(images: torch.Tensor, 
                output_dir: str, 
                class_name: str, 
                start_idx: int = 0,
                save_format: str = "png",
                quality: int = 95) -> List[str]:
    """
    Save generated images to disk.
    
    Args:
        images (torch.Tensor): Batch of images to save
        output_dir (str): Output directory
        class_name (str): Name of the class
        start_idx (int): Starting index for naming
        save_format (str): Image format to save
        quality (int): Image quality (for JPEG)
        
    Returns:
        List of saved file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    saved_paths = []
    batch_size = images.shape[0]
    
    for i in range(batch_size):
        # Convert tensor to PIL Image
        img_tensor = images[i]
        
        # Denormalize from [-1, 1] to [0, 255]
        img_tensor = (img_tensor + 1) / 2.0
        img_tensor = torch.clamp(img_tensor, 0, 1)
        
        # Convert to PIL Image
        img_array = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_array)
        
        # Generate filename
        filename = f"{class_name}_{start_idx + i:06d}.{save_format}"
        filepath = os.path.join(output_dir, filename)
        
        # Save image
        if save_format.lower() == 'jpg' or save_format.lower() == 'jpeg':
            img_pil.save(filepath, 'JPEG', quality=quality)
        else:
            img_pil.save(filepath, save_format.upper())
        
        saved_paths.append(filepath)
    
    return saved_paths


def create_image_grid(images: torch.Tensor, 
                     grid_size: int = 8, 
                     normalize: bool = True,
                     padding: int = 2) -> torch.Tensor:
    """
    Create a grid of images for visualization.
    
    Args:
        images (torch.Tensor): Batch of images
        grid_size (int): Size of the grid (e.g., 8 for 8x8 grid)
        normalize (bool): Whether to normalize images
        padding (int): Padding between images
        
    Returns:
        Grid tensor
    """
    # Ensure we don't exceed the number of images
    num_images = min(images.shape[0], grid_size * grid_size)
    images_subset = images[:num_images]
    
    # Create grid
    grid = vutils.make_grid(images_subset, 
                           nrow=grid_size, 
                           padding=padding, 
                           normalize=normalize)
    
    return grid


def display_grid(grid: torch.Tensor, 
                title: str = "Generated Images",
                figsize: Tuple[int, int] = (12, 12),
                save_path: Optional[str] = None) -> None:
    """
    Display and optionally save an image grid.
    
    Args:
        grid (torch.Tensor): Image grid tensor
        title (str): Title for the plot
        figsize (Tuple): Figure size
        save_path (str): Optional path to save the plot
    """
    plt.figure(figsize=figsize)
    plt.axis("off")
    plt.title(title, fontsize=16, pad=20)
    
    # Convert grid to numpy array and display
    grid_np = grid.permute(1, 2, 0).numpy()
    plt.imshow(grid_np)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"Grid saved to: {save_path}")
    
    plt.show()


def save_metadata(metadata: dict, output_dir: str, filename: str = "generation_metadata.json"):
    """
    Save generation metadata to JSON file.
    
    Args:
        metadata (dict): Metadata dictionary
        output_dir (str): Output directory
        filename (str): Metadata filename
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to: {filepath}")


def organize_output_by_class(output_dir: str, 
                           class_names: List[str]) -> None:
    """
    Create organized directory structure for output.
    
    Args:
        output_dir (str): Main output directory
        class_names (List[str]): List of class names
    """
    # Create main output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create subdirectories for each class
    for class_name in class_names:
        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # Create subdirectories for different types
        os.makedirs(os.path.join(class_dir, "raw"), exist_ok=True)
        os.makedirs(os.path.join(class_dir, "enhanced"), exist_ok=True)
        os.makedirs(os.path.join(class_dir, "grids"), exist_ok=True)


def calculate_image_stats(images: torch.Tensor) -> dict:
    """
    Calculate statistics for a batch of images.
    
    Args:
        images (torch.Tensor): Batch of images
        
    Returns:
        Dictionary containing image statistics
    """
    # Denormalize from [-1, 1] to [0, 1]
    images_norm = (images + 1) / 2.0
    
    stats = {
        'mean': float(images_norm.mean()),
        'std': float(images_norm.std()),
        'min': float(images_norm.min()),
        'max': float(images_norm.max()),
        'shape': list(images.shape)
    }
    
    return stats


def resize_images(images: torch.Tensor, 
                 target_size: Tuple[int, int]) -> torch.Tensor:
    """
    Resize images to target size.
    
    Args:
        images (torch.Tensor): Batch of images
        target_size (Tuple[int, int]): Target size (height, width)
        
    Returns:
        Resized images tensor
    """
    # Convert to PIL Images, resize, and convert back
    resized_images = []
    
    for i in range(images.shape[0]):
        img_tensor = images[i]
        
        # Denormalize
        img_tensor = (img_tensor + 1) / 2.0
        img_tensor = torch.clamp(img_tensor, 0, 1)
        
        # Convert to PIL
        img_array = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_array)
        
        # Resize
        img_pil_resized = img_pil.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert back to tensor
        img_array_resized = np.array(img_pil_resized) / 255.0
        img_tensor_resized = torch.from_numpy(img_array_resized).permute(2, 0, 1)
        
        # Renormalize to [-1, 1]
        img_tensor_resized = img_tensor_resized * 2 - 1
        
        resized_images.append(img_tensor_resized)
    
    return torch.stack(resized_images)
