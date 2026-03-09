import pandas as pd
import sys
from pathlib import Path

# ensure project root is on path so we can import our package
sys.path.insert(0, str(Path(__file__).parent.parent))

from price_predictor.src.feature_engineering import(
    FeatureEngineer,
    MinMaxScaling,
    StandardScaling,
    LogTransformation,
    OneHotEncoding
)
from zenml import step

@step
def feature_engineering_step(
    df: pd.DataFrame, strategy: str = "log", features:list = None) -> pd.DataFrame:
    """Performs feature engineering using FeatureEngineer and selected strategy."""
    #Ensures features is a list
    if features is None:
        features = []

    if strategy == "log":
        engineer = FeatureEngineer(LogTransformation(features))
    elif strategy == "standard_scaling":
        engineer = FeatureEngineer(StandardScaling(features))
    elif strategy == "minmax_scaling":
        engineer = FeatureEngineer(MinMaxScaling(features))
    elif strategy == "onehot_encoding":
        engineer = FeatureEngineer(OneHotEncoding(features))
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")
    
    transformed_df = engineer.apply_feature_engineering(df)
    return transformed_df
