from abc import ABC, abstractmethod
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Abstract base class for univariate analysis strategy

#This class defines a common interface for univariate analysis strategies.
class UnivariateAnalysisStrategy(ABC):
    @abstractmethod
    def analyze(self, df: pd.DataFrame, feature: str):
        """
        Perform univatiate analysis on a specifiv feature of the dataframe.
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be analyzed.
        feature (str): The name of the feature to be analyzed.
        
        Returns:
        None: This method visualize the distribution of the feature
        """
        pass

#Concreate strategy for numerical features.

#This strategy analyses numerical features by plotting their distribution.
class NumericalUnivariateAnalysis(UnivariateAnalysisStrategy):
    def analyze(self, df:pd.DataFrame, feature: str):
        """
        Plots the distribution of the numerical feature using a histogram and KDE.
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be analyzed.
        feature (str): The name of the numerical feature to be analyzed.
        
        Returns:
        None: Displays the histogram with KDE plot.
        """
        plt.figure(figsize=(10, 6))
        sns.histplot(df[feature], kde=True, bins=30)
        plt.title(f'Distribution of {feature}')
        plt.xlabel(feature)
        plt.ylabel('Frequency')
        plt.show()

#Concreate strategy for categorical features.

#This strategy analyses categorical features by plotting their count distribution.
class CategoricalUnivariateAnalysis(UnivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature: str):
        """
        Plots the distribution of a categorical feature using a bar plot.

        Parameters:
        df (pd.DataFrame): The dataframe containing the data.
        feature (str): The name of the categorical feature/column to be analyzed.

        Returns:
        None: Displays a bar plot showing the frequency of each category.
        """
        plt.figure(figsize=(10,6))
        sns.countplot(x=feature, data=df, palette='muted')
        plt.title(f'Distribution of {feature}')
        plt.xlabel(feature)
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.show()

#Contex class that uses a UnivatiateAnalysisStrategy
# 
# #This class allows you to switch between different inivariate analysis strategies.
class UnivariateAnalyzer:
    def __init__(self, strategy: UnivariateAnalysisStrategy):
        """
        Initializes the Univariateanalyszer with a specific analysis strategy.
        
        Parameters:
        strategy (UnivariteAnalysisStrategy): The strategy to be used for univariate analysis.
        
        Returns:
        None:"""

        self._strategy = strategy

    def set_strategy(self, strategy: UnivariateAnalysisStrategy):
        """
        Sets a new strategy for univariate analysis.
        
        Parameters:
        strategy (UnivariateAnalysisStrategy): The new strategy to be used for univariate analysis.
        
        Returns:
        None
        """
        self._strategy = strategy

    def execute_analysis(self, df: pd.DataFrame, feature: str):
        """
        Executes the univariate analysis using the current strategy.

        Parameters:
        df (pd.DataFrame): The dataframe containing the data.
        feature (str): The name of the feature/column to be analyzed.

        Returns:
        None: Executes the strategy's analysis method and visualizes the results.
        """
        self._strategy.analyze(df, feature)       

