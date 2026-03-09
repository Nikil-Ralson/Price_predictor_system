import logging
from abc import ABC, abstractmethod
import pandas as pd

#Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

#Abstract class for missing value handlying strategy.
class MissingValueHandlingStrategy(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Abstract method to handle missing values in the Dataframe.
        
        Parameters:
        df (pd.DataFrame): The DataFrame with potential missing values.
        
        Returns:
        pd.DataFrame: A DataFrame with missing values handled according to the strategy.
        """
        pass

#Concreate strategy for dropping missing values
class DropMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self, axis=0, thresh=None):
        """
        Initiates the DropMissingValuesStrategy with specified parameters.
        
        Parameters:
        axis (int): The axis along which to drop missing values. 0 for rows, 1 for columns. Default is 0.
        tresh (int): The threshold for non-NA values required to keep the row/column. Default is None.
        """
        self.axis = axis
        self.thresh = thresh

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drops rows or columns with missing values based on the axis and threshold.
        
        Parameters:
        df (pd.DataFrame): The DataFrame with potential missing values.
        
        Returns:
        pd.DataFrame: the dataframe with missing values dropped."""

        logging.info(f"Dropping missing values with axis={self.axis} and thresh={self.thresh}")
        df_cleaned = df.dropna(axis=self.axis, thresh=self.thresh)
        logging.info("Missing values dropped.")
        return df_cleaned
#concreate strategy for filling missing values
class FillMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self, method='mean', fill_value=None):
        """
        Initiates the Fillmissingvaluesstrategy with a specific method or fill value.
        Parameters:
        method (str): The method to fill missing values (mean, median, mode, or constant).
        fill_value=any: The constant value to fill missing values when method = 'constant'."""
        
        self.method = method
        self.fill_value = fill_value

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fills missing values using the specified method or constant value.
        
        Parameters:
        df (pd.DataFrame): The DataFrame with potential missing values.
        Returns:
        pd.DataFrame: A DataFrame with missing values filled according to the specified method or constant value.
        """
        logging.info(f"Filling missing values using method: {self.method}")

        df_cleaned = df.copy()
        if self.method =='mean':
            numeric_columns = df_cleaned.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].mean()
            )
        elif self.method == 'median':
            numeric_columns = df_cleaned.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].median()
            )
        elif self.method == 'mode':
            for column in df_cleaned.columns:
                df_cleaned[column].fillna(df[column].mode().iloc[0], inplace = True)
        elif self.method == 'constant':
            df_cleaned.fillna(self.fill_value)
        else:
            logging.warning(f"Unknown method '{self.method}' specified. No missing values filled.")

        logging.info("Missing values filled.")
        return df_cleaned
    
#Context class for handling missing values
class MissingValueHandler:
    def __init__(self, strategy: MissingValueHandlingStrategy):
        """
        Initializes the missingValueHandler with a specific missing value handling strategy.
        
        Parameters:
        strategy (MissingValueHandlingStrategy): The strategy to be used for handling missing values.
        """
        self._strategy = strategy

    def set_strategy(self, strategy: MissingValueHandlingStrategy):
        """
        Sets a new strategy for handling missing values.
        
        Parameters:
        strategy (MissingValueHandlingStrategy): The new strategy to be used for handling missing values.
        """
        logging.info("Switching missing value handling strategy.")

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes the missing value handling using the current strategy.
        
        Parameters:
        df (pd.DataFrame): The DataFrame with potential missing values.
        Returns:
        pd.DataFrame: A DataFrame with missing values handled according to the current strategy.
        """
        logging.info("Executing missing value handling strategy.")
        return self._strategy.handle(df)
    

