from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Abstract Base Class for Multivariate Analysis

# This class defines a template for performing multivariate analysis.
# Subclasses can override specific steps like correlation heatmap and pair plot generation.
class MultivariateAnalysisTemplate(ABC):
    def analyze(self, df: pd.DataFrame):
        """
        Perform a comprehensive multivariate analysis by generatinfg a correlation heatmp and pair plot
        Parameters:
        df (pd.DataFrame): The DataFrame containing the data to be analyzed.
        
        Returns:
        None: This method performs the analysis and visualizes the results.
        """
        self.generate_correlation_heatmap(df)
        self.generate_pairplot(df)

    @abstractmethod
    def generate_correlation_heatmap(self, df:pd.DataFrame):
        """
        Generates a correlation heatmap for the numerical features in the DataFrame.
        
        Parameters:
        df (pd.DataFrame): The DataFrame containing the data to be analyzed.
        
        Returns:
        None: This method should create and display a correlation heatmap.
        """
        pass
    @abstractmethod
    def generate_pairplot(self, df: pd.DataFrame):
        """
        Generate and display a pair plot of the selected features.

        Parameters:
        df (pd.DataFrame): The dataframe containing the data to be analyzed.

        Returns:
        None: This method should generate and display a pair plot.
        """
        pass

# Concrete Class for Multivariate Analysis with Correlation Heatmap and Pair Plot
# This class implements the methods to generate a correlation heatmap and a pair plot.
class SimpleMultivariateAnalysis(MultivariateAnalysisTemplate):
    def generate_correlation_heatmap(self, df: pd.DataFrame):
        """
        Generates and displays a correlation heatmap for the numerical feature in the dataframe.
        
        Parameters:
        df (pd.DataFrame): The DataFrame containing the data to be analyzed.
        Returns:
        None: Displays a correlation heatmap.
        """

        plt.figure(figsize=(10,6))
        sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap = "coolwarm", linewidths=0.5)
        plt.title("Correlation Heatmap")
        plt.show()

    def generate_pairplot(self, df: pd.DataFrame):
        """
        Generates and displays a pair plot for the selected features in the dataframe.

        Parameters:
        df (pd.DataFrame): The dataframe containing the data to be analyzed.

        Returns:
        None: Displays a pair plot for the selected features.
        """
        sns.pairplot(df)
        plt.suptitle("Pair Plot", y=1.02)
        plt.show()
