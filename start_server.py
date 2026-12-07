"""Run the service interactively or headlessly through Windows Task Scheduler."""
import logging
from logging.handlers import RotatingFileHandler
import uvicorn
import config


def configure_file_logging() -> None:
    """Capture Uvicorn startup/runtime errors when pythonw has no console."""
    log_dir = config.ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    handler = RotatingFileHandler(log_dir / "service.log", maxBytes=2_000_000, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
    if not any(isinstance(item, RotatingFileHandler) and getattr(item, "baseFilename", None) == handler.baseFilename for item in root.handlers):
        root.addHandler(handler)


if __name__ == "__main__":
    configure_file_logging()
    # Keep reload=False: reloading would load the large face model more than once.
    ssl_options = {}
    if config.USE_HTTPS:
        if not config.SSL_CERT_FILE or not config.SSL_KEY_FILE:
            raise RuntimeError("USE_HTTPS=true requires SSL_CERT_FILE and SSL_KEY_FILE")
        ssl_options = {
            "ssl_certfile": config.SSL_CERT_FILE,
            "ssl_keyfile": config.SSL_KEY_FILE,
        }
    uvicorn.run(
        "app:app",
        host=config.APP_HOST,
        port=config.APP_PORT,
        reload=False,
        log_config=None,
        **ssl_options,
    )
