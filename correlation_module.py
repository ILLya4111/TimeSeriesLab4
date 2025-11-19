"""
Модуль кореляційного аналізу
"""
import pandas as pd
import numpy as np


class CorrelationAnalyzer:
    """Клас для кореляційного аналізу часових рядів"""

    def correlation_analysis(self, data_dict):
        """
        Кореляційний аналіз часових рядів

        Parameters:
        -----------
        data_dict : dict
            Словник {назва: часовий_ряд}

        Returns:
        --------
        dict : результати аналізу
        """
        print(f"\nКОРЕЛЯЦІЙНИЙ АНАЛІЗ")

        df = pd.DataFrame(data_dict)

        # 1. КОРЕЛЯЦІЙНА МАТРИЦЯ
        corr_matrix = df.corr()

        print(f"\n1. КОРЕЛЯЦІЙНА МАТРИЦЯ (PEARSON):")
        print(corr_matrix.to_string())

        # 2. КОВАРІАЦІЙНА МАТРИЦЯ
        cov_matrix = df.cov()

        print(f"\n2. КОВАРІАЦІЙНА МАТРИЦЯ:")
        print(cov_matrix.to_string())

        # 3. НАЙСИЛЬНІШІ КОРЕЛЯЦІЇ
        corr_pairs = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                corr_pairs.append((cols[i], cols[j], corr_matrix.iloc[i, j]))

        corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

        print(f"\n3. НАЙСИЛЬНІШІ КОРЕЛЯЦІЇ:")
        for col1, col2, corr in corr_pairs[:5]:
            print(f"   {col1} - {col2}: {corr:.4f}")

        return {
            'correlation_matrix': corr_matrix,
            'covariance_matrix': cov_matrix,
            'top_correlations': corr_pairs
        }
