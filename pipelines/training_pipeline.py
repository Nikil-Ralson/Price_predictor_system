import sys
from pathlib import Path

# Add parent directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from zenml import Model, pipeline, step
from price_predictor.steps.data_ingestion_step import data_ingestion_step
from price_predictor.steps.handle_missing_values_step import handle_missing_values_step
from price_predictor.steps.feature_engineering_step import feature_engineering_step
from price_predictor.steps.outliers_detection_step import outlier_detection_step
from price_predictor.steps.data_splitter_step import data_splitter_step
from price_predictor.steps.model_building_step import model_building_step
from price_predictor.steps.model_evaluator_step import model_evaluator_step

@pipeline(
    model=Model(
        #The name uniquely identifies this model
        name="prices_predictor"
    ),
)
def ml_pipeline():
    """Define an end-to-end ML pipeline."""

    #Data ingestion step
    raw_data = data_ingestion_step(
        file_path= "/mnt/e/MLOps/price_predictor/price_predictor/data/archive.zip"
    )

    # Handling missing values step
    filled_data = handle_missing_values_step(raw_data)

    # Feature engineering step
    engineered_data = feature_engineering_step(
        filled_data, strategy="log", features=["Gr Liv Area", "SalePrice"]
    )

    #Outlier detection step
    clean_data = outlier_detection_step(engineered_data, column_name='SalePrice')
    
    # Data Splitting Step
    X_train, X_test, y_train, y_test = data_splitter_step(clean_data, target_column="SalePrice")

    # Model building step
    model = model_building_step(X_train=X_train, y_train=y_train)

    # Model Evaluation step
    evaluation_metrics, mse = model_evaluator_step(trained_model=model, X_test=X_test, y_test=y_test)
    return model

if __name__ == '__main__':
    run = ml_pipeline()