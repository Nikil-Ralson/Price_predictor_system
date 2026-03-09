import os

import sys
from pathlib import Path

# Add parent directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pipelines.training_pipeline import ml_pipeline
from zenml import pipeline
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step
from price_predictor.steps.dynamic_importer import dynamic_importer
from price_predictor.steps.model_loader import model_loader
from price_predictor.steps.pediction_service_loader import prediction_service_loader
from price_predictor.steps.predictor import predictor

requirements_file = os.path.join(os.path.dirname(__file__), "requirements.txt")

@pipeline
def continuous_deployment_pipeline():
    """Run a training job and deploy an MLflow deployment"""
    # Run the training pipeline
    trained_model = ml_pipeline()

    #Re-Deploy the trained model
    mlflow_model_deployer_step(workers=3, deploy_decision=True, model=trained_model)

@pipeline(enable_cache=False)
def inference_pipeline():
    """Run a batch inference job with a data loaded from API"""
    #Load batch data for inference
    batch_data = dynamic_importer()

    # Load the deployed model service
    model_deployment_service = prediction_service_loader(
        pipeline_name = "continuous_deployment_pipeline",
        step_name = "mlflow_model_deployer_step",
    )

    # Run prediction on batch data
    predictor(service=model_deployment_service, input_data=batch_data)
