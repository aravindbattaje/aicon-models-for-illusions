# Author: Aravind Battaje

from dataclasses import dataclass
from enum import Enum
import logging

@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration"""

    class LoggingLevel(Enum):
        DEBUG = logging.DEBUG
        """Debug level"""

        INFO = logging.INFO
        """Info level"""

        WARNING = logging.WARNING
        """Warning level"""

        ERROR = logging.ERROR
        """Error level"""

        CRITICAL = logging.CRITICAL
        """Critical level"""

    log_level : LoggingLevel = LoggingLevel.INFO
    """Logging level"""

    log_to_file : bool = False
    """If True, logging will be done to a file.
    The file will be located at:
    experiment_dir / 'experiment_log.log'"""

    log_format : str = '[%(levelname)s] %(message)s'
    """Format of the log messages."""


