# core/model_proxy.py

"""
Model Proxy System for ComfyUI Automation Engine

This module implements the core ModelProxy architecture that manages model state,
configuration, and resource lifecycle in ComfyUI workflows. The system supports
multiple backend integrations, ComfyUI memory management and 
explicit unload controls.
"""

import hashlib
from typing import Dict, Any, Optional


class ModelProxy:
    """
    A proxy class for managing model state and configuration in ComfyUI.
    
    Encapsulates the loading/unloading, parameters, and resource management of LLM/VL models.
    Designed to support multiple backend implementations while providing a consistent interface.
    """

    def __init__(self, model_name: str, config: Dict[str, Any] = None, backend_type: str = "lmstudio"):
        """
        Initialize ModelProxy with model name and configuration
        
        Args:
            model_name (str): Name or identifier of the model
            config (dict): Configuration parameters for the model including backend-specific settings 
            backend_type (str): Type of backend ('lmstudio', 'openai', etc.)
        """
        self.model_name = model_name
        self.backend_type = backend_type
        self.config = config or {}
        self._model_instance = None  # Actual backend-specific model instance  
        self._is_loaded = False      # Track if model is currently loaded in memory
        self._backend_client = None  # Backend client for this proxy
        
    @property  
    def is_loaded(self) -> bool:
        """Check if model is currently loaded"""
        return self._is_loaded
    
    @property
    def backend_client(self):
        """Get the backend client associated with this proxy"""
        return self._backend_client
        
    @backend_client.setter
    def backend_client(self, client):
        """Set the backend client for this proxy"""
        self._backend_client = client
    
    def load_model(self, **kwargs) -> object:
        """
        Load the model into memory.
        In ComfyUI context: should be called by loader node at execution time.
        
        Args:
            **kwargs: Additional arguments passed during load
            
        Returns:
            object: The loaded model instance
        """
        if self._is_loaded:
            # If already loaded, return existing instance
            return self._model_instance
            
        try:
            # This method will be implemented in concrete backend classes
            # For now, we'll raise NotImplementedError to indicate this is abstract behavior
            raise NotImplementedError("Subclasses must implement load_model")
        except Exception as e:
            raise RuntimeError(f"Failed to load model {self.model_name}: {str(e)}")
    
    def unload_model(self, force_unload: bool = False) -> None:
        """
        Unload the model from memory.
        In ComfyUI context: should be called by inference node when explicitly requested.
        
        Args:
            force_unload (bool): Force unload even if not explicitly requested
        """
        if not self._is_loaded:
            return
            
        try:
            # This will be implemented in concrete backend classes  
            raise NotImplementedError("Subclasses must implement unload_model")
        except Exception as e:
            raise RuntimeError(f"Failed to unload model {self.model_name}: {str(e)}")
    
    def get_model_instance(self) -> object:
        """Get the actual loaded model instance"""
        if not self.is_loaded:
            raise RuntimeError("Model is not currently loaded")
        return self._model_instance
        
    def set_config_parameter(self, key: str, value: Any) -> None:
        """Set configuration parameter for this model"""
        self.config[key] = value
    
    def get_config_parameter(self, key: str, default_value: Any = None) -> Any:
        """Get configuration parameter for this model"""
        return self.config.get(key, default_value)
        
    def get_model_identifier(self) -> str:
        """
        Generate unique identifier combining model name and config hash.
        Used to identify if same model with different params needs reloading.
        """
        # Create a hash of the configuration to distinguish between instances  
        config_str = str(sorted(self.config.items()))
        return f"{self.model_name}_{hashlib.md5(config_str.encode()).hexdigest()[:8]}"

    def get_config_hash(self) -> str:
        """Get hash of current configuration for comparison purposes"""
        config_str = str(sorted(self.config.items()))
        return hashlib.md5(config_str.encode()).hexdigest()


class ModelRegistry:
    """
    Central registry to manage all active ModelProxy instances.
    
    Provides global resource management compatible with ComfyUI's node execution model
    where multiple nodes might share the same underlying model instance.
    """

    def __init__(self):
        self._models = {}  # model_identifier -> ModelProxy instance
        
    @classmethod  
    def get_instance(cls) -> "ModelRegistry":
        """Singleton access method"""
        if not hasattr(cls, '_instance'):
            cls._instance = cls()
        return cls._instance
        
    def register_model(self, proxy: ModelProxy) -> None:
        """Register a new model with the registry using unique identifier"""
        model_id = proxy.get_model_identifier() 
        self._models[model_id] = proxy
        
    def get_model(self, model_identifier: str) -> Optional[ModelProxy]:
        """Retrieve existing model by unique identifier"""
        return self._models.get(model_identifier)
        
    def unregister_model(self, model_identifier: str) -> bool:
        """Remove model from registry (returns True if removed successfully)"""
        if model_identifier in self._models:
            # If the model is loaded, unload it first
            model = self._models[model_identifier]
            if model.is_loaded:
                try:
                    model.unload_model()
                except Exception:
                    pass  # Continue with removal even if unloading failed
            
            del self._models[model_identifier]
            return True
        return False
        
    def get_active_models(self) -> Dict[str, ModelProxy]:
        """Get dictionary of all currently loaded models"""
        return {identifier: proxy for identifier, proxy in self._models.items() if proxy.is_loaded}
        
    def clear_all_models(self):
        """Clear all registered models and unload any that are loaded"""
        for model_id in list(self._models.keys()):
            self.unregister_model(model_id)
