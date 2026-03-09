from abc import ABC, abstractmethod

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Abstract  base class for missing values analysis

# This class defines a template for missing value analysis
# Subclass must implement the methods to identify and visualize missing values.
class MissingValuesAnalysisTemplate(ABC):
    def analyze(self, df: pd.DataFrame):
        """
        Performs a complete missing values analysis by identifying and visualizing missing values.
        
        Parameters:
        df (pd.DataFrame
        
        Returns:
        None: This method performs the analysis and visualizes missing values.
        """
        self.identify_missing_values(df)
        self.visualize_missing_values(df)

    @abstractmethod
    def identify_missing_values(self, df: pd.DataFrame):
        """
        Identifies missing values in the DataFrame.
        Parameters:
        df (pd.DataFrame): The DataFrame to be analyzed.
        
        Returns:
        None: This method prints the count of missing values for each column.
        """

        pass

    @abstractmethod
    def visualize_missing_values(self, df: pd.DataFrame):
        """
        Visualize missing values in the dataframe
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be visualized.
        
        Returns:
        None: This method should create a visualization (e.g., heatmap) of missing values.
        """
        pass

#Concreate class for Missing Values Identification

# This class implements methods to identify and visualize missing values in the dataframe.
class SimpleMisssingValuesAnalysis(MissingValuesAnalysisTemplate):
    def identify_missing_values(self, df: pd.DataFrame):
        """
        prints the count of missing values for each column in the dataframe.
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be analyzed.
        
        Returns:
        None: This method prints the count of missing values for each column.
        """

        print("\nMissing Value count by column:")
        missing_values = df.isnull().sum()
        print(missing_values[missing_values > 0])

    def visualize_missing_values(self, df: pd.DataFrame):
        """
        Creates a heatmap to visualize missing values in the dataframe.
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be visualized.
        
        Returns:
        None: This method creates a heatmap of missing values.
        """

        plt.figure(figsize=(10, 6))
        sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
        plt.title('Missing Values Heatmap')
        plt.show()