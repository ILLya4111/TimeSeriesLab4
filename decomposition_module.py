"""
Модуль декомпозиції часових рядів
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose, STL
import warnings
warnings.filterwarnings('ignore')


class TimeSeriesDecomposer:
    """Клас для декомпозиції часових рядів"""

    def decompose_series(self, series, period=30, method='additive'):
        """
        Декомпозиція часового ряду на компоненти

        Parameters:
        -----------
        series : pd.Series або np.array
            Часовий ряд для декомпозиції
        period : int
            Період сезонності
        method : str
            'additive' або 'multiplicative'

        Returns:
        --------
        dict : словник з компонентами (trend, seasonal, residual, original)
        """
        print(f"\nДЕКОМПОЗИЦІЯ ЧАСОВОГО РЯДУ ({method})")

        try:
            if len(series) >= 2 * period:
                # STL декомпозиція (більш стійка)
                stl = STL(series, period=period, seasonal=13)
                result = stl.fit()

                decomp = {
                    'trend': result.trend,
                    'seasonal': result.seasonal,
                    'residual': result.resid,
                    'original': series
                }

                print(f"  STL декомпозиція (період={period})")
                print(f"  Тренд: міні={np.nanmin(result.trend):.4f}, макс={np.nanmax(result.trend):.4f}")
                print(f"  Сезонність: міні={np.nanmin(result.seasonal):.4f}, макс={np.nanmax(result.seasonal):.4f}")
                print(f"  Залишки: μ={np.nanmean(result.resid):.4f}, σ={np.nanstd(result.resid):.4f}")

            else:
                # Класична декомпозиція
                result = seasonal_decompose(series, model=method, period=period, extrapolate_trend='freq')

                decomp = {
                    'trend': result.trend,
                    'seasonal': result.seasonal,
                    'residual': result.resid,
                    'original': series
                }

                print(f"Класична декомпозиція (період={period})")

            return decomp

        except Exception as e:
            print(f"Помилка декомпозиції: {e}")
            return None

    def analyze_components(self, decomposition):
        """Аналіз компонентів декомпозиції"""
        if not decomposition:
            return None

        analysis = {}

        # Аналіз тренду
        trend = decomposition['trend'].dropna()
        trend_diff = np.diff(trend)

        analysis['trend_direction'] = 'зростаючий' if np.mean(trend_diff) > 0 else 'спадаючий'
        analysis['trend_strength'] = np.std(trend) / np.std(decomposition['original'])

        # Аналіз сезонності
        seasonal = decomposition['seasonal'].dropna()
        analysis['seasonal_strength'] = np.std(seasonal) / np.std(decomposition['original'])
        analysis['seasonal_amplitude'] = np.max(seasonal) - np.min(seasonal)

        # Аналіз залишків
        residual = decomposition['residual'].dropna()
        analysis['residual_mean'] = np.mean(residual)
        analysis['residual_std'] = np.std(residual)

        print(f"\n  Тренд: {analysis['trend_direction']}, сила={analysis['trend_strength']:.3f}")
        print(f"  Сезонність: сила={analysis['seasonal_strength']:.3f}, амплітуда={analysis['seasonal_amplitude']:.4f}")
        print(f"  Залишки: μ={analysis['residual_mean']:.4f}, σ={analysis['residual_std']:.4f}")

        return analysis