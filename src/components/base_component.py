import logging
import time
import uuid
from abc import ABC, abstractmethod
from functools import wraps
from typing import List, Union, Optional, Any, Dict


class RequestIdMixin:
    """Mixin to add request IDs to log messages for tracking."""
    _request_id = None

    @property
    def request_id(self) -> str:
        if self._request_id is None:
            self._request_id = str(uuid.uuid4())[:8]
        return self._request_id

    def set_request_id(self, request_id: str):
        self._request_id = request_id


class TimingMixin:
    """Mixin to add timing information to log messages."""
    _start_time: Optional[float] = None

    def start_timer(self) -> float:
        self._start_time = time.time()
        return self._start_time

    def stop_timer(self) -> float:
        if self._start_time is None:
            return 0.0
        elapsed = time.time() - self._start_time
        self._start_time = None
        return elapsed

    def log_timing(self, message: str, elapsed: float):
        """Log a message with timing information."""
        self.logger.info(f"[⏱ {elapsed:.2f}s] {message}")


def log_errors(logger):
    """Decorator to catch exceptions and log them."""
    def decorator(run):
        @wraps(run)
        def wrapper(*args, **kwargs):
            try:
                return run(*args, **kwargs)
            except Exception as e:
                logger.error(f"An error occurred: {str(e)}", exc_info=True)
                raise  # Re-raise so caller can handle
        return wrapper
    return decorator


class BaseComponent(RequestIdMixin, TimingMixin, ABC):
    """Base component with request ID and timing support."""

    def __init__(self, logger_name: str):
        self.logger = self._configure_logger(logger_name)

    @log_errors
    @abstractmethod
    def run(
        self,
        input: Union[str, List[float]],
        **kwargs,
    ) -> str:
        """Comment"""

    @log_errors
    async def run_async(
        self,
        input: Union[str, List[float]],
        **kwargs,
    ) -> str:
        """Comment"""

    @staticmethod
    def _configure_logger(component_name: str) -> logging.Logger:
        logger = logging.getLogger(component_name)
        logger.setLevel(logging.INFO)

        # Avoid adding duplicate handlers
        if logger.handlers:
            return logger

        # Console handler with structured format
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(
            '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

        # File handler for persistent logs
        try:
            file_handler = logging.FileHandler('logs/logs.txt')
            file_handler.setLevel(logging.INFO)
            file_formatter = logging.Formatter(
                '%(asctime)s | %(name)s | %(levelname)s | [%(request_id)s] | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            # Add request_id to formatter via context
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
        except OSError:
            # Logs directory may not exist in some environments
            pass

        return logger

    def log_error(self, error_message: str, exception: Optional[Exception] = None):
        """Centralized error handling."""
        self.logger.error(f"[{self.request_id}] {error_message}")
        if exception:
            self.logger.error(f"[{self.request_id}] Exception: {str(exception)}", exc_info=True)

    def info(self, message: str):
        """Log an info message with request ID."""
        self.logger.info(f"[{self.request_id}] {message}")

    def error(self, message: str):
        """Log an error message with request ID."""
        self.logger.error(f"[{self.request_id}] {message}")

    def warning(self, message: str):
        """Log a warning message with request ID."""
        self.logger.warning(f"[{self.request_id}] {message}")
