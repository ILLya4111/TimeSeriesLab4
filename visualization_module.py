"""
Модуль візуалізації результатів
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.cluster.hierarchy import dendrogram

plt.rcParams['figure.figsize'] = (24, 16)
plt.rcParams['font.size'] = 10


class ResultsVisualizer:
    """Клас для візуалізації результатів аналізу"""

    def visualize_all_results(self, original_data, decompositions, properties_dict,
                             cluster_results, corr_results, synthetic_data, data_source):
        """
        Комплексна візуалізація всіх результатів

        Parameters:
        -----------
        original_data : dict
            Оригінальні часові ряди
        decompositions : dict
            Результати декомпозиції
        properties_dict : dict
            Властивості рядів
        cluster_results : dict
            Результати кластеризації
        corr_results : dict
            Результати кореляційного аналізу
        synthetic_data : dict
            Синтетичні дані
        data_source : str
            Джерело даних для назви файлу
        """
        print(f"\nВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ")

        n_series = len(original_data)

        # Створюємо велику фігуру
        fig = plt.figure(figsize=(24, 18))

        plot_idx = 1

        # РЯД 1: Оригінальні часові ряди
        for name, series in original_data.items():
            ax = plt.subplot(5, max(3, n_series), plot_idx)
            ax.plot(series, linewidth=1.5, label=name, color='blue')
            ax.set_title(f'{name}\n(Оригінальні дані)', fontweight='bold', fontsize=11)
            ax.set_xlabel('Час', fontsize=9)
            ax.set_ylabel('Значення', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            plot_idx += 1

        # РЯД 2: Декомпозиція - тренд
        for name in original_data.keys():
            if name in decompositions and decompositions[name]:
                ax = plt.subplot(5, max(3, n_series), plot_idx)
                ax.plot(decompositions[name]['trend'], linewidth=2, color='red', label='Тренд')
                ax.set_title(f'{name}\n(Тренд)', fontweight='bold', fontsize=11)
                ax.set_xlabel('Час', fontsize=9)
                ax.set_ylabel('Значення', fontsize=9)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            plot_idx += 1

        # РЯД 3: Сезонність
        for name in original_data.keys():
            if name in decompositions and decompositions[name]:
                ax = plt.subplot(5, max(3, n_series), plot_idx)
                ax.plot(decompositions[name]['seasonal'], linewidth=1.5, color='green', label='Сезонність')
                ax.set_title(f'{name}\n(Сезонність)', fontweight='bold', fontsize=11)
                ax.set_xlabel('Час', fontsize=9)
                ax.set_ylabel('Значення', fontsize=9)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            plot_idx += 1

        # РЯД 4: Кореляційна матриця + Дендрограма
        if len(original_data) > 1:
            # Кореляційна матриця
            ax = plt.subplot(5, max(3, n_series), plot_idx)
            sns.heatmap(corr_results['correlation_matrix'], annot=True, fmt='.3f',
                       cmap='coolwarm', center=0, square=True, ax=ax,
                       cbar_kws={'label': 'Кореляція'}, annot_kws={'size': 9})
            ax.set_title('Кореляційна матриця', fontweight='bold', fontsize=11)
            plot_idx += 1

            # Дендрограма
            if cluster_results and 'linkage_matrix' in cluster_results:
                ax = plt.subplot(5, max(3, n_series), plot_idx)
                dendrogram(cluster_results['linkage_matrix'],
                          labels=cluster_results['series_names'], ax=ax)
                ax.set_title('Ієрархічна кластеризація', fontweight='bold', fontsize=11)
                ax.set_xlabel('Часові ряди', fontsize=9)
                ax.set_ylabel('Відстань', fontsize=9)
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=8)
                plot_idx += 1

        # РЯД 5: Порівняння реальних та синтетичних даних
        for name in original_data.keys():
            if name in synthetic_data:
                ax = plt.subplot(5, max(3, n_series), plot_idx)
                min_len = min(len(original_data[name]), len(synthetic_data[name]))
                ax.plot(original_data[name][:min_len], linewidth=1.5, alpha=0.7,
                       label='Реальні', color='blue')
                ax.plot(synthetic_data[name][:min_len], linewidth=1.5, alpha=0.7,
                       label='Синтетичні', color='orange', linestyle='--')
                ax.set_title(f'{name}\n(Порівняння)', fontweight='bold', fontsize=11)
                ax.set_xlabel('Час', fontsize=9)
                ax.set_ylabel('Значення', fontsize=9)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
                plot_idx += 1

        plt.tight_layout()
        filename = f'lab4_results_{data_source}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n Графіки збережено: {filename}")
        plt.close()

        return filename
