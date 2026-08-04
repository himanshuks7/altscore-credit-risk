"""Structured logging configuration for AltScore pipeline."""

import sys
from loguru import logger

# Remove default handler
logger.remove()

# Console handler with color formatting
logger.add(
    sys.stdout,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    ),
    level="INFO",
    colorize=True,
)

# File handler for persistent logs
logger.add(
    "logs/altscore_{time:YYYY-MM-DD}.log",
    rotation="10 MB",
    retention="30 days",
    level="DEBUG",
    format=(
        "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
        "{name}:{function}:{line} | {message}"
    ),
)


def get_logger(name: str):
    """Get a named logger instance.
    
    Args:
        name: Module name for the logger context.
        
    Returns:
        Configured loguru logger instance.
    """
    return logger.bind(name=name)
