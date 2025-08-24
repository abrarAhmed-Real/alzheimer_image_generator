"""
Generator model for Alzheimer's dataset image generation using DCGAN architecture.
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    DCGAN Generator for generating Alzheimer's brain scan images.
    
    Architecture:
    - Input: Latent vector z (nz x 1 x 1)
    - Output: Generated image (nc x image_size x image_size)
    """
    
    def __init__(self, nz=100, ngf=64, nc=3, image_size=64):
        """
        Initialize the Generator.
        
        Args:
            nz (int): Size of latent vector
            ngf (int): Size of feature maps in generator
            nc (int): Number of channels in output image
            image_size (int): Size of output image (should be power of 2)
        """
        super(Generator, self).__init__()
        self.nz = nz
        self.ngf = ngf
        self.nc = nc
        self.image_size = image_size
        
        # Calculate number of layers needed based on image size
        num_layers = int(torch.log2(torch.tensor(image_size / 4)))
        
        layers = []
        in_channels = nz
        
        # First layer: nz -> ngf * 8
        layers.extend([
            nn.ConvTranspose2d(in_channels, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True)
        ])
        in_channels = ngf * 8
        
        # Middle layers: progressively reduce feature maps
        for i in range(num_layers - 1):
            out_channels = max(ngf, in_channels // 2)
            layers.extend([
                nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True)
            ])
            in_channels = out_channels
        
        # Final layer: generate output image
        layers.append(nn.ConvTranspose2d(in_channels, nc, 4, 2, 1, bias=False))
        layers.append(nn.Tanh())
        
        self.main = nn.Sequential(*layers)
    
    def forward(self, input):
        """
        Forward pass through the generator.
        
        Args:
            input (torch.Tensor): Latent vector of shape (batch_size, nz, 1, 1)
            
        Returns:
            torch.Tensor: Generated images of shape (batch_size, nc, image_size, image_size)
        """
        return self.main(input)
    
    def generate_images(self, num_images, device='cpu'):
        """
        Generate a batch of images.
        
        Args:
            num_images (int): Number of images to generate
            device (str): Device to use for generation
            
        Returns:
            torch.Tensor: Generated images
        """
        self.eval()
        with torch.no_grad():
            noise = torch.randn(num_images, self.nz, 1, 1, device=device)
            fake_images = self(noise).detach().cpu()
        return fake_images


def load_generator(model_path, device='cpu', **kwargs):
    """
    Load a pre-trained generator model.
    
    Args:
        model_path (str): Path to the model weights
        device (str): Device to load the model on
        **kwargs: Additional arguments for Generator initialization
        
    Returns:
        Generator: Loaded generator model
    """
    # Map configuration parameters to Generator constructor parameters
    generator_kwargs = {}
    
    # Map num_channels to nc
    if 'num_channels' in kwargs:
        generator_kwargs['nc'] = kwargs['num_channels']
    
    # Map latent_dim to nz
    if 'latent_dim' in kwargs:
        generator_kwargs['nz'] = kwargs['latent_dim']
    
    # Map generator_features to ngf
    if 'generator_features' in kwargs:
        generator_kwargs['ngf'] = kwargs['generator_features']
    
    # Map image_size
    if 'image_size' in kwargs:
        generator_kwargs['image_size'] = kwargs['image_size']
    
    # Set defaults if not provided
    generator_kwargs.setdefault('nz', 100)
    generator_kwargs.setdefault('ngf', 64)
    generator_kwargs.setdefault('nc', 3)
    generator_kwargs.setdefault('image_size', 64)
    
    generator = Generator(**generator_kwargs)
    
    try:
        # Try loading as state dict first
        state_dict = torch.load(model_path, map_location=device)
        if isinstance(state_dict, dict):
            generator.load_state_dict(state_dict)
        else:
            # If it's a full model, extract the state dict
            generator.load_state_dict(state_dict.state_dict())
    except Exception as e:
        print(f"Warning: Could not load model weights from {model_path}: {e}")
        print("Using randomly initialized weights.")
    
    generator.to(device)
    return generator
