"""
Centralized logging for DJI Tello drone controller.
Provides structured logging with custom levels for drone operations.
"""

import logging
import sys
from datetime import datetime
from typing import Optional


# Custom log levels
COMMAND = 25  # Between INFO and WARNING
AI_DECISION = 24
SAFETY = 26
TELEMETRY = 23

# Register custom levels
logging.addLevelName(COMMAND, "COMMAND")
logging.addLevelName(AI_DECISION, "AI")
logging.addLevelName(SAFETY, "SAFETY")
logging.addLevelName(TELEMETRY, "TELEMETRY")


class DroneLogger(logging.Logger):
    """Extended logger with drone-specific log methods."""

    def command(self, msg: str, *args, **kwargs):
        """Log a drone command execution."""
        if self.isEnabledFor(COMMAND):
            self._log(COMMAND, msg, args, **kwargs)

    def ai_decision(self, msg: str, *args, **kwargs):
        """Log an AI decision or action."""
        if self.isEnabledFor(AI_DECISION):
            self._log(AI_DECISION, msg, args, **kwargs)

    def safety(self, msg: str, *args, **kwargs):
        """Log a safety check or warning."""
        if self.isEnabledFor(SAFETY):
            self._log(SAFETY, msg, args, **kwargs)

    def telemetry(self, msg: str, *args, **kwargs):
        """Log telemetry data."""
        if self.isEnabledFor(TELEMETRY):
            self._log(TELEMETRY, msg, args, **kwargs)


class ColoredFormatter(logging.Formatter):
    """Formatter with colored output for terminal."""
    
    COLORS = {
        "DEBUG": "\033[36m",      # Cyan
        "INFO": "\033[32m",       # Green
        "COMMAND": "\033[34m",    # Blue
        "AI": "\033[35m",         # Magenta
        "TELEMETRY": "\033[33m",  # Yellow
        "SAFETY": "\033[33m",     # Yellow
        "WARNING": "\033[33m",    # Yellow
        "ERROR": "\033[31m",      # Red
        "CRITICAL": "\033[41m",   # Red background
    }
    RESET = "\033[0m"
    
    ICONS = {
        "DEBUG": "🔍",
        "INFO": "ℹ️ ",
        "COMMAND": "📡",
        "AI": "🤖",
        "TELEMETRY": "📊",
        "SAFETY": "⚠️ ",
        "WARNING": "⚠️ ",
        "ERROR": "❌",
        "CRITICAL": "🚨",
    }

    def format(self, record: logging.LogRecord) -> str:
        levelname = record.levelname
        color = self.COLORS.get(levelname, "")
        icon = self.ICONS.get(levelname, "")
        record.levelname = f"{color}{icon} {levelname}{self.RESET}"
        record.msg = f"{color}{record.msg}{self.RESET}"
        return super().format(record)


def get_logger(name: str = "gemini-fly", level: int = logging.DEBUG) -> DroneLogger:
    """
    Get or create a DroneLogger instance.
    
    Args:
        name: Logger name (default: "gemini-fly")
        level: Logging level (default: DEBUG)
    
    Returns:
        Configured DroneLogger instance
    """
    # Set custom logger class
    logging.setLoggerClass(DroneLogger)
    
    logger = logging.getLogger(name)
    
    # Only configure if not already configured
    if not logger.handlers:
        logger.setLevel(level)
        
        # Console handler with colors
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        formatter = ColoredFormatter(
            fmt="%(asctime)s │ %(levelname)s │ %(message)s",
            datefmt="%H:%M:%S"
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    return logger


def setup_file_logging(logger: DroneLogger, log_dir: str = "logs") -> None:
    """
    Add file handler to logger for persistent logs.
    
    Args:
        logger: Logger instance to add file handler to
        log_dir: Directory for log files
    """
    import os
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"flight_{timestamp}.log")
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    
    file_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-10s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)


# Default logger instance
log = get_logger()
