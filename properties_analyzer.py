"""
Модуль аналізу властивостей часових рядів
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
import warnings
warnings.filterwarnings('ignore')


class PropertiesAnalyzer:
    """Клас для аналізу властивостей часових рядів"""

    def analyze_properties(self, series, name='Series'):
        """
        Комплексний аналіз властивостей часового ряду

        Returns:
        --------
        dict : словник з властивостями
        """
        print(f"\nАНАЛІЗ ВЛАСТИВОСТЕЙ: {name}")

        properties = {}

        # 1. СТАТИСТИЧНІ ХАРАКТЕРИСТИКИ
        properties['mean'] = np.mean(series)
        properties['std'] = np.std(series)
        properties['min'] = np.min(series)
        properties['max'] = np.max(series)
        properties['median'] = np.median(series)
        properties['variance'] = np.var(series)
        properties['cv'] = properties['std'] / properties['mean'] if properties['mean'] != 0 else 0

        print(f"\n1. СТАТИСТИЧНІ ХАРАКТЕРИСТИКИ:")
        print(f"   Середнє: {properties['mean']:.4f}")
        print(f"   Ст. відхилення: {properties['std']:.4f}")
        print(f"   Мін/Макс: {properties['min']:.4f} / {properties['max']:.4f}")
        print(f"   Медіана: {properties['median']:.4f}")
        print(f"   Коеф. варіації: {properties['cv']:.4f}")

        # 2. ТЕСТ СТАЦІОНАРНОСТІ (ADF)
        try:
            adf_result = adfuller(series.dropna())
            properties['adf_statistic'] = adf_result[0]
            properties['adf_pvalue'] = adf_result[1]
            properties['is_stationary_adf'] = adf_result[1] < 0.05

            print(f"\n2. ТЕСТ СТАЦІОНАРНОСТІ (ADF):")
            print(f"   Статистика: {adf_result[0]:.4f}")
            print(f"   P-value: {adf_result[1]:.4f}")
            print(f"   Стаціонарний: {'ТАК' if adf_result[1] < 0.05 else 'НІ'}")
        except:
            properties['is_stationary_adf'] = None
            print(f"\n2. ТЕСТ ADF: не вдалося виконати")

        # 3. ТЕСТ KPSS
        try:
            kpss_result = kpss(series.dropna(), regression='c')
            properties['kpss_statistic'] = kpss_result[0]
            properties['kpss_pvalue'] = kpss_result[1]
            properties['is_stationary_kpss'] = kpss_result[1] > 0.05

            print(f"\n3. ТЕСТ СТАЦІОНАРНОСТІ (KPSS):")
            print(f"   Статистика: {kpss_result[0]:.4f}")
            print(f"   P-value: {kpss_result[1]:.4f}")
            print(f"   Стаціонарний: {'ТАК' if kpss_result[1] > 0.05 else 'НІ'}")
        except:
            properties['is_stationary_kpss'] = None
            print(f"\n3. ТЕСТ KPSS: не вдалося виконати")

        # 4. ПОКАЗНИК ХЕРСТА (фрактальний аналіз)
        try:
            hurst = self.calculate_hurst(series.dropna())
            properties['hurst'] = hurst

            print(f"\n4. ФРАКТАЛЬНИЙ АНАЛІЗ:")
            print(f"   Показник Херста: {hurst:.4f}")
            if hurst < 0.5:
                print(f"   - Антиперсистентний (повертається до середнього)")
            elif hurst > 0.5:
                print(f"   - Персистентний (тренд)")
            else:
                print(f"   - Випадкове блукання")
        except:
            properties['hurst'] = None
            print(f"\n4. ФРАКТАЛЬНИЙ АНАЛІЗ: не вдалося виконати")

        # 5. АВТОКОРЕЛЯЦІЯ
        try:
            lag1_autocorr = pd.Series(series).autocorr(lag=1)
            properties['autocorr_lag1'] = lag1_autocorr

            print(f"\n5. АВТОКОРЕЛЯЦІЯ:")
            print(f"   Lag-1: {lag1_autocorr:.4f}")
        except:
            properties['autocorr_lag1'] = None
            print(f"\n5. АВТОКОРЕЛЯЦІЯ: не вдалося виконати")

        return properties

    def calculate_hurst(self, series):
        """Розрахунок показника Херста (R/S аналіз)"""
        lags = range(2, min(100, len(series)//2))
        tau = []

        for lag in lags:
            pp = np.array([series[i:i+lag] for i in range(0, len(series), lag) if len(series[i:i+lag]) == lag])

            if len(pp) == 0:
                continue

            mean_pp = pp.mean(axis=1, keepdims=True)
            std_pp = pp.std(axis=1, keepdims=True)

            if np.any(std_pp == 0):
                continue

            Y = np.cumsum(pp - mean_pp, axis=1)
            R = np.max(Y, axis=1) - np.min(Y, axis=1)
            S = std_pp.flatten()

            if np.any(S == 0):
                continue

            RS = R / S
            tau.append(np.mean(RS))

        if len(tau) < 2:
            return 0.5

        poly = np.polyfit(np.log(list(lags)[:len(tau)]), np.log(tau), 1)
        return poly[0]