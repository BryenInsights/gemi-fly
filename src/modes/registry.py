"""
Mode registry for dynamic mode loading and management.
Allows modes to be registered via decorator and loaded by name.
"""

from typing import Dict, Type, List, Optional
from .base import BaseMode


class ModeRegistry:
    """
    Registry for mission modes.
    
    Modes are registered via the @ModeRegistry.register decorator
    and can be retrieved by name for dynamic loading.
    """
    
    _modes: Dict[str, Type[BaseMode]] = {}
    
    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a mode class.
        
        Usage:
            @ModeRegistry.register("exploration")
            class ExplorationMode(BaseMode):
                ...
        
        Args:
            name: Unique mode identifier
        """
        def decorator(mode_class: Type[BaseMode]):
            if name in cls._modes:
                raise ValueError(f"Mode '{name}' is already registered")
            cls._modes[name] = mode_class
            return mode_class
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Optional[Type[BaseMode]]:
        """
        Get a mode class by name.
        
        Args:
            name: Mode identifier
            
        Returns:
            Mode class or None if not found
        """
        return cls._modes.get(name)
    
    @classmethod
    def get_or_raise(cls, name: str) -> Type[BaseMode]:
        """
        Get a mode class by name, raising if not found.
        
        Args:
            name: Mode identifier
            
        Returns:
            Mode class
            
        Raises:
            KeyError: If mode not registered
        """
        if name not in cls._modes:
            available = ", ".join(cls._modes.keys()) or "none"
            raise KeyError(f"Mode '{name}' not found. Available: {available}")
        return cls._modes[name]
    
    @classmethod
    def list_modes(cls) -> List[str]:
        """
        List all registered mode names.
        
        Returns:
            List of mode identifiers
        """
        return list(cls._modes.keys())
    
    @classmethod
    def clear(cls):
        """Clear all registered modes (for testing)."""
        cls._modes.clear()
