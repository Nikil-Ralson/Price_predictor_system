import sys
from pathlib import Path

# ensure project root is on path so we can import our package
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from price_predictor.src.handle_missing_values import DropMissingValuesStrategy, FillMissingValuesStrategy, MissingValueHandler
from zenml import step

@step
def handle_missing_values_step(df: pd.DataFrame, strategy:str ='mean') -> pd.DataFrame:
    """Handles missing values using MissingValueHandler and the specified strategy."""

    if strategy == "drop":
        handler = MissingValueHandler(DropMissingValuesStrategy(axis=0))
    elif strategy in ['mean', 'median', 'mode', 'constant']:
        handler = MissingValueHandler(FillMissingValuesStrategy(method=strategy))
    else:
        raise ValueError(f"Unsupported missing value handling strategy: {strategy}")
    
    cleaned_df = handler.handle_missing_values(df)
    return cleaned_df
