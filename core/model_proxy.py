import hashlib
from typing import Dict, Any, Optional
from contextlib import contextmanager
import atexit
import logging

logger = logging.getLogger(__name__)

class ModelProxy:
    """Encapsulates model information and state for sharing"""
    
    def __init__(self, client, model_name: str, config: Dict[str, Any], model_type: str):
        self.client = client
        self.model_name = model_name
        self.config = config
        self.type = model_type
        self.ref_count = 0
        self.loaded_in_vram = False
        
    def __hash__(self):
        # Create hash from key components for dictionary lookups
        return hash((self.model_name, str(sorted(self.config.items()))))
    
    def __eq__(self, other):
        if not isinstance(other, ModelProxy):
            return False
        return (self.model_name == other.model_name and 
                self.config == other.config)

class ModelRegistry:
    """Manages shared model instances with reference counting"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.instances = {}
        return cls._instance
    
    def get_or_create(self, client, model_name: str, config: Dict[str, Any], model_type: str) -> ModelProxy:
        """Get existing instance or create new one with shared reference counting"""
        key = (model_name, hash(str(sorted(config.items()))))
        
        if key not in self.instances:
            proxy = ModelProxy(client, model_name, config, model_type)
            self.instances[key] = proxy
        else:
            proxy = self.instances[key]
            
        proxy.ref_count += 1
        return proxy
    
    def release(self, proxy: ModelProxy):
        """Decrement reference count and cleanup if needed"""
        proxy.ref_count -= 1
        if proxy.ref_count <= 0:
            # Cleanup logic here (e.g., unload from VRAM)
            try:
                if hasattr(proxy.client, 'unload_model'):
                    proxy.client.unload_model(proxy.model_name)
            except Exception as e:
                logger.warning(f"Error releasing model {proxy.model_name}: {e}")
