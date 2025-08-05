import logging
from google.cloud import storage
from google.api_core import exceptions
from config import settings

# Initialize client as None. It will be created "lazily" only when first needed.
storage_client = None

def upload_to_gcs(local_file_path: str, destination_blob_name: str) -> bool:
    """
    Uploads a file to the configured GCS bucket.
    Initializes the GCS client on the first call if the feature is enabled.
    """
    global storage_client

    # Primary Guard: If the feature is disabled in .env, do nothing and exit successfully.
    if not settings.GCS_BUCKET_NAME:
        return False

    # If the feature IS enabled, try to initialize the client if it hasn't been already.
    if storage_client is None:
        try:
            logging.info("First GCS upload attempt: Initializing Google Cloud Storage client...")
            storage_client = storage.Client()
            logging.info("GCS client initialized successfully.")
        except Exception as e:
            # This is a fatal configuration error for the GCS feature.
            logging.error(f"GCS client initialization failed. Disabling uploads for this session. Error: {e}")
            # By returning False here, we prevent any further upload attempts.
            return False
    
    # If we are here, the client should be ready. Proceed with the upload.
    try:
        bucket = storage_client.bucket(settings.GCS_BUCKET_NAME)
        blob = bucket.blob(destination_blob_name)
        
        logging.info(f"Attempting to upload {local_file_path} to gs://{settings.GCS_BUCKET_NAME}/{destination_blob_name}")
        blob.upload_from_filename(local_file_path)
        
        logging.info("Upload successful.")
        return True
    except FileNotFoundError:
        logging.error(f"Local file not found for upload: {local_file_path}")
        return False
    except exceptions.GoogleAPICallError as e:
        logging.error(f"Failed to upload {local_file_path} to GCS. API Error: {e}")
        return False
    except Exception as e:
        logging.error(f"An unexpected error occurred during GCS upload: {e}")
        return False