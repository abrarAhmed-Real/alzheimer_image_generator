"""
Configuration management utilities for Alzheimer's image generation.
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """
    Configuration manager for Alzheimer's image generation.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Returns:
            Dict containing configuration
        """
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key (str): Configuration key (supports dot notation)
            default (Any): Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_generation_counts(self) -> Dict[str, int]:
        """
        Get the number of images to generate for each class.
        
        Returns:
            Dictionary mapping class names to generation counts
        """
        return self.get('generation', {})
    
    def get_model_config(self) -> Dict[str, Any]:
        """
        Get model configuration parameters.
        
        Returns:
            Dictionary containing model configuration
        """
        return self.get('model', {})
    
    def get_model_paths(self) -> Dict[str, str]:
        """
        Get paths to pre-trained models for each class.
        
        Returns:
            Dictionary mapping class names to model paths
        """
        return self.get('model_paths', {})
    
    def get_generation_settings(self) -> Dict[str, Any]:
        """
        Get generation settings.
        
        Returns:
            Dictionary containing generation settings
        """
        return self.get('generation_settings', {})
    
    def get_enhancement_settings(self) -> Dict[str, Any]:
        """
        Get image enhancement settings.
        
        Returns:
            Dictionary containing enhancement settings
        """
        return self.get('enhancement', {})
    
    def get_output_settings(self) -> Dict[str, Any]:
        """
        Get output organization settings.
        
        Returns:
            Dictionary containing output settings
        """
        return self.get('output', {})
    
    def validate(self) -> bool:
        """
        Validate configuration file.
        
        Returns:
            True if configuration is valid
        """
        required_sections = ['generation', 'model', 'model_paths']
        
        for section in required_sections:
            if section not in self.config:
                print(f"Error: Missing required section '{section}' in configuration")
                return False
        
        # Validate generation counts
        generation = self.get_generation_counts()
        if not generation:
            print("Error: No generation counts specified")
            return False
        
        for class_name, count in generation.items():
            if not isinstance(count, int) or count <= 0:
                print(f"Error: Invalid generation count for {class_name}: {count}")
                return False
        
        # Validate model paths
        model_paths = self.get_model_paths()
        for class_name, path in model_paths.items():
            if not os.path.exists(path):
                print(f"Warning: Model file not found for {class_name}: {path}")
        
        return True
    
    def print_summary(self):
        """
        Print a summary of the configuration.
        """
        print("=" * 50)
        print("CONFIGURATION SUMMARY")
        print("=" * 50)
        
        print("\nGeneration Counts:")
        for class_name, count in self.get_generation_counts().items():
            print(f"  {class_name}: {count} images")
        
        print(f"\nTotal images to generate: {sum(self.get_generation_counts().values())}")
        
        print("\nModel Configuration:")
        model_config = self.get_model_config()
        for key, value in model_config.items():
            print(f"  {key}: {value}")
        
        print("\nOutput Directory:", self.get_generation_settings().get('output_dir', 'generated_images'))
        print("Device:", self.get_generation_settings().get('device', 'cpu'))
        print("=" * 50)


def load_config(config_path: str = "config.yaml") -> Config:
    """
    Load configuration from file.
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        Config object
    """
    return Config(config_path)
