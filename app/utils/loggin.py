import logging

def setup_logging():
    # Define the logging format
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Configure the logging
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler()  # Output logs to the console
        ]
    )
    
    # Get the root logger
    logger = logging.getLogger("app")
    return logger

class TryExcept:
    def __enter__(self):
        # Setup code here
        print("Entering the block")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Teardown code here
        if exc_type is not None:
            print(f"An exception occurred: {exc_val}")
        print("Exiting the block")
