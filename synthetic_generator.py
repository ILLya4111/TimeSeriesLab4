"""
Модуль генерації синтетичних даних
"""
import numpy as np
from scipy import stats


class SyntheticDataGenerator:
    """Клас для генерації синтетичних часових рядів"""

    def synthesize_model_data(self, properties, decomposition, length=365):
        """
        Генерація синтетичних даних на основі властивостей

        Parameters:
        -----------
        properties : dict
            Властивості реального ряду
        decomposition : dict
            Декомпозиція реального ряду
        length : int
            Довжина синтетичного ряду

        Returns:
        --------
        np.array : синтетичний часовий ряд
        """
        print(f"\nСИНТЕЗ МОДЕЛЬНИХ ДАНИХ")

        # 1. ТРЕНД
        if decomposition and 'trend' in decomposition:
            trend = decomposition['trend']
            trend_clean = trend.dropna()

            x = np.arange(len(trend_clean))
            coeffs = np.polyfit(x, trend_clean, deg=2)

            x_new = np.linspace(0, len(trend_clean), length)
            synthetic_trend = np.polyval(coeffs, x_new)

            print(f" Тренд (поліном 2-го степеня)")
        else:
            synthetic_trend = np.linspace(properties['mean'], properties['mean'], length)
            print(f" Тренд (константа)")

        # 2. СЕЗОННІСТЬ
        if decomposition and 'seasonal' in decomposition:
            seasonal = decomposition['seasonal'].dropna()

            n_repeats = length // len(seasonal) + 1
            synthetic_seasonal = np.tile(seasonal, n_repeats)[:length]

            print(f" Сезонність (період={len(seasonal)})")
        else:
            synthetic_seasonal = np.zeros(length)
            print(f" Сезонність (відсутня)")

        # 3. ШУМ
        noise_std = properties.get('std', 1.0) * 0.1
        synthetic_noise = np.random.normal(0, noise_std, length)

        print(f" Шум (σ={noise_std:.4f})")

        # КОМБІНУВАННЯ
        synthetic_series = synthetic_trend + synthetic_seasonal + synthetic_noise

        print(f"\n СИНТЕТИЧНИЙ РЯД:")
        print(f"   Довжина: {length}")
        print(f"   Середнє: {np.mean(synthetic_series):.4f}")
        print(f"   Ст. відхилення: {np.std(synthetic_series):.4f}")

        return synthetic_series

    def validate_synthetic_data(self, original, synthetic):
        """Порівняння реальних та синтетичних даних"""
        print(f"\nВАЛІДАЦІЯ СИНТЕТИЧНИХ ДАНИХ")

        # 1. СТАТИСТИЧНЕ ПОРІВНЯННЯ
        print(f"\n1. СТАТИСТИЧНЕ ПОРІВНЯННЯ:")
        print(f"{'':20} {'Реальні':>15} {'Синтетичні':>15} {'Різниця':>15}")

        metrics = {
            'Середнє': (np.mean(original), np.mean(synthetic)),
            'Ст. відхилення': (np.std(original), np.std(synthetic)),
            'Мін': (np.min(original), np.min(synthetic)),
            'Макс': (np.max(original), np.max(synthetic)),
            'Медіана': (np.median(original), np.median(synthetic))
        }

        for name, (real, synth) in metrics.items():
            diff = abs(real - synth) / real * 100 if real != 0 else 0
            print(f"{name:20} {real:>15.4f} {synth:>15.4f} {diff:>14.2f}%")

        # 2. ТЕСТ КОЛМОГОРОВА-СМИРНОВА
        ks_stat, ks_pvalue = stats.ks_2samp(original, synthetic)

        print(f"\n2. ТЕСТ КОЛМОГОРОВА-СМИРНОВА:")
        print(f"   Статистика: {ks_stat:.4f}")
        print(f"   P-value: {ks_pvalue:.4f}")
        print(f"   Розподіли схожі: {'ТАК' if ks_pvalue > 0.05 else 'НІ'}")

        # 3. КОРЕЛЯЦІЯ
        min_len = min(len(original), len(synthetic))
        correlation = np.corrcoef(original[:min_len], synthetic[:min_len])[0, 1]

        print(f"\n3. КОРЕЛЯЦІЯ:")
        print(f"   Коефіцієнт: {correlation:.4f}")

        return {
            'metrics': metrics,
            'ks_test': (ks_stat, ks_pvalue),
            'correlation': correlation
        }
