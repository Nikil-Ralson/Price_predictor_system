import sys
from pathlib import Path

# ensure project root is on path so we can import our package
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from price_predictor.src.ingest_data import DataIngestorFactory
from zenml import step

@step
def data_ingestion_step(file_path: str) -> pd.DataFrame:
    """Ingest data from a ZIP file using the appropriate DataIngestor."""
    #Detrmine the file extension
    file_extension = ".zip"

    #Get the appropriate DataIngestor
    data_ingestor = DataIngestorFactory.get_data_ingestor(file_extension)

    #Ingest the data and load it into a DataFrame
    df = data_ingestor.ingest(file_path)
    return df