import logging
import sys


def setup_logger(name: str) -> logging.Logger:
    """
    Create a logger that prints step-by-step logs in the terminal.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    return logging.getLogger(name)