import logging 


def get_logger(name=__name__):
    """
    Creates and returns a configured logger instance.

    Why use a custom logger?
    - Consistent log format across files
    - Avoid duplicate handlers
    - Easy debugging in API & background tasks

    Parameters:
    - name: logger name (usually file/module name)

    Returns:
    - logging.Logger instance
    """

    logger = logging.getLogger(name)
    if not logger.handlers:

        handler = logging.StreamHandler()
        fmt = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
        handler.setFormatter(logging.Formatter(fmt))

        logger.addHandler(handler)

        logger.setLevel(logging.INFO)

    return logger
