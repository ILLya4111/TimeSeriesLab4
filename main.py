"""
Головний модуль запуску програми
"""
import sys
import numpy as np
import pandas as pd

# Імпорт всіх модулів
from data_loader import DataLoader
from decomposition_module import TimeSeriesDecomposer
from properties_analyzer import PropertiesAnalyzer
from clustering_module import TimeSeriesClusterer
from correlation_module import CorrelationAnalyzer
from synthetic_generator import SyntheticDataGenerator
from visualization_module import ResultsVisualizer


class TimeSeriesAnalysisSystem:
    """Головна система аналізу часових рядів"""

    def __init__(self):
        # Ініціалізація модулів
        self.data_loader = DataLoader()
        self.decomposer = TimeSeriesDecomposer()
        self.properties_analyzer = PropertiesAnalyzer()
        self.clusterer = TimeSeriesClusterer()
        self.correlator = CorrelationAnalyzer()
        self.synthesizer = SyntheticDataGenerator()
        self.visualizer = ResultsVisualizer()

    def run_full_analysis(self):
        """Повний цикл аналізу"""
        print("ЛАБОРАТОРНА РОБОТА №4")
        print("Пошук закономірностей в структурах Time Series")
        print("Автор: Ващишин Ілля Леонідович, Група: ІО-25")
        print("Завдання: ІІІ рівень (Група вимог 1 + Група вимог 2)")

        #Чатсина 1: група вимог
        print("\n" + "="*70)
        print("ГРУПА ВИМОГ 1")
        print("Аналіз реальних даних з API НБУ")
        print("="*70)

        # ЕТАП 1.1: Парсинг з API НБУ
        df_nbu = self.data_loader.parse_nbu_data()

        if df_nbu is None:
            print("\n✗ Помилка завантаження даних з НБУ!")
            return

        # ЕТАП 1.2: Підготовка даних
        original_data_nbu = self.data_loader.prepare_time_series(df_nbu, '1')

        if len(original_data_nbu) == 0:
            print("\n Немає придатних даних!")
            return

        # ЕТАП 1.3-1.9: Повний аналіз реальних даних
        results_nbu = self._perform_complete_analysis(
            original_data_nbu,
            "NBU_API",
            "РЕАЛЬНІ ДАНІ (API НБУ)"
        )

        #Частина 2: група вимог 2
        print("\n\n" + "="*70)
        print("ГРУПА ВИМОГ 2")
        print("Доведення ефективності на DataSet")
        print("="*70)

        # ЕТАП 2.1: Завантаження Excel DataSet
        df_excel = self.data_loader.load_excel_dataset()

        if df_excel is None:
            print("\nПропуск аналізу DataSet")
            self._print_final_summary(results_nbu, None)
            return

        # ЕТАП 2.2: Підготовка даних
        original_data_excel = self.data_loader.prepare_time_series(df_excel, '2')

        if len(original_data_excel) == 0:
            print("\nНемає придатних даних у DataSet!")
            self._print_final_summary(results_nbu, None)
            return

        # ЕТАП 2.3-2.9: Повний аналіз DataSet
        results_excel = self._perform_complete_analysis(
            original_data_excel,
            self.data_loader.data_source,
            "DATASET (EXCEL)"
        )

        #Частина 3: порівняння результатів
        print("\n\n" + "="*70)
        print("ПОРІВНЯННЯ РЕЗУЛЬТАТІВ")
        print("="*70)

        self._print_final_summary(results_nbu, results_excel)

        print("\nАНАЛІЗ ЗАВЕРШЕНО УСПІШНО!")
        print(f"\nЗгенеровані файли:")
        print(f"  1. lab4_results_NBU_API.png - візуалізація реальних даних")
        print(f"  2. lab4_results_{self.data_loader.data_source}.png - візуалізація DataSet")
        print(f"  3. lab4_parsed_nbu_data.csv - парсені дані з НБУ")

    def _perform_complete_analysis(self, original_data, data_source, title):
        """
        Виконання повного циклу аналізу для одного набору даних

        Returns:
        --------
        dict : результати аналізу
        """
        print(f"\nАНАЛІЗ: {title}")

        results = {}

        # ЕТАП 3: ДЕКОМПОЗИЦІЯ
        print("\nЕТАП 3: ДЕКОМПОЗИЦІЯ ЧАСОВИХ РЯДІВ")

        decompositions = {}
        for name, series in original_data.items():
            period = min(30, len(series) // 3)
            decomp = self.decomposer.decompose_series(series, period=period)
            if decomp:
                decompositions[name] = decomp
                self.decomposer.analyze_components(decomp)

        results['decompositions'] = decompositions

        # ЕТАП 4: АНАЛІЗ ВЛАСТИВОСТЕЙ
        print("\nЕТАП 4: АНАЛІЗ ВЛАСТИВОСТЕЙ")

        properties_dict = {}
        for name, series in original_data.items():
            props = self.properties_analyzer.analyze_properties(series, name=name)
            properties_dict[name] = props

        results['properties'] = properties_dict

        # ЕТАП 5: КЛАСТЕРИЗАЦІЯ
        print("\nЕТАП 5: КЛАСТЕРИЗАЦІЯ")

        if len(original_data) > 1:
            cluster_results = self.clusterer.cluster_analysis(original_data)
            results['clustering'] = cluster_results
        else:
            cluster_results = None
            results['clustering'] = None
            print("\nластеризація потребує більше 1 часового ряду")

        # ЕТАП 6: КОРЕЛЯЦІЙНИЙ АНАЛІЗ
        print("\nЕТАП 6: КОРЕЛЯЦІЙНИЙ АНАЛІЗ")

        if len(original_data) > 1:
            corr_results = self.correlator.correlation_analysis(original_data)
            results['correlation'] = corr_results
        else:
            import pandas as pd
            corr_results = {'correlation_matrix': pd.DataFrame()}
            results['correlation'] = corr_results
            print("\nКореляційний аналіз потребує більше 1 часового ряду")

        # ЕТАП 7: СИНТЕЗ МОДЕЛЬНИХ ДАНИХ
        print("\nЕТАП 7: СИНТЕЗ МОДЕЛЬНИХ ДАНИХ")

        synthetic_data = {}
        validations = {}
        for name, series in original_data.items():
            print(f"\n--- Синтез для: {name} ---")

            props = properties_dict[name]
            decomp = decompositions.get(name)

            synth_series = self.synthesizer.synthesize_model_data(
                props, decomp, length=len(series)
            )
            synthetic_data[name] = synth_series

            # Валідація
            validation = self.synthesizer.validate_synthetic_data(series, synth_series)
            validations[name] = validation

        results['synthetic'] = synthetic_data
        results['validations'] = validations

        # ЕТАП 8: ВІЗУАЛІЗАЦІЯ
        print("\nЕТАП 8: ВІЗУАЛІЗАЦІЯ")

        self.visualizer.visualize_all_results(
            original_data, decompositions, properties_dict,
            cluster_results, corr_results, synthetic_data,
            data_source
        )

        # ЕТАП 9: ВИСНОВКИ
        self.print_conclusions(properties_dict, corr_results, cluster_results, title, validations)

        results['original_data'] = original_data
        results['data_source'] = data_source

        return results

    def _print_final_summary(self, results_nbu, results_excel):
        """Фінальне порівняння результатів обох груп вимог"""
        print("ФІНАЛЬНЕ ПОРІВНЯННЯ РЕЗУЛЬТАТІВ")

        print("\n1. СТАТИСТИЧНЕ ПОРІВНЯННЯ НАБОРІВ ДАНИХ:")
        print(f"{'':30} {'Реальні дані (НБУ)':>20} {'DataSet (Excel)':>20}")

        # Кількість рядів
        n_series_nbu = len(results_nbu['original_data'])
        n_series_excel = len(results_excel['original_data']) if results_excel else 0
        print(f"{'Кількість рядів':30} {n_series_nbu:>20} {n_series_excel:>20}")

        # Середня довжина
        avg_len_nbu = np.mean([len(s) for s in results_nbu['original_data'].values()])
        avg_len_excel = np.mean([len(s) for s in results_excel['original_data'].values()]) if results_excel else 0
        print(f"{'Середня довжина':30} {avg_len_nbu:>20.0f} {avg_len_excel:>20.0f}")

        print("\n2. ЕФЕКТИВНІСТЬ МЕТОДІВ:")

        # Стаціонарність
        stat_nbu = sum(1 for p in results_nbu['properties'].values()
                      if p.get('is_stationary_adf'))
        stat_excel = sum(1 for p in results_excel['properties'].values()
                        if p.get('is_stationary_adf')) if results_excel else 0

        print(f"\n   Стаціонарні ряди:")
        print(f"     НБУ: {stat_nbu}/{n_series_nbu} ({stat_nbu/n_series_nbu*100:.1f}%)")
        if results_excel:
            print(f"     Excel: {stat_excel}/{n_series_excel} ({stat_excel/n_series_excel*100:.1f}%)")

        # Якість синтезу
        print(f"\n   Якість синтетичних даних (середня кореляція):")
        avg_corr_nbu = np.mean([v['correlation'] for v in results_nbu['validations'].values()])
        print(f"     НБУ: {avg_corr_nbu:.4f}")

        if results_excel:
            avg_corr_excel = np.mean([v['correlation'] for v in results_excel['validations'].values()])
            print(f"     Excel: {avg_corr_excel:.4f}")

    def print_conclusions(self, properties_dict, corr_results, cluster_results, dataset_name, validations):
        """Виведення висновків про виявлені закономірності"""
        print(f"\nВИСНОВКИ: {dataset_name}")

        print("\n1. ВЛАСТИВОСТІ ЧАСОВИХ РЯДІВ:")
        for name, props in properties_dict.items():
            print(f"\n   {name}:")

            # Стаціонарність
            if props.get('is_stationary_adf') is not None:
                if props['is_stationary_adf']:
                    print(f"      • Стаціонарний ряд (ADF тест)")
                    print(f"        - Математичне очікування та дисперсія постійні")
                    print(f"        - Можна застосовувати класичні методи прогнозування")
                else:
                    print(f"      • Нестаціонарний ряд (ADF тест)")
                    print(f"        - Присутній тренд або змінна дисперсія")
                    print(f"        - Потребує диференціювання або детрендування")

            # Фрактальність
            if props.get('hurst') is not None:
                h = props['hurst']
                if h < 0.5:
                    print(f"      • Антиперсистентний (H={h:.3f})")
                    print(f"        - Схильний до повернення до середнього")
                    print(f"        - Mean-reversion стратегії можуть бути ефективні")
                elif h > 0.5:
                    print(f"      • Персистентний (H={h:.3f})")
                    print(f"        - Тренд зберігається в майбутньому")
                    print(f"        - Trend-following стратегії доцільні")
                else:
                    print(f"      • Випадкове блукання (H={h:.3f})")
                    print(f"        - Поведінка непередбачувана")

            # Варіабельність
            cv = props['cv']
            print(f"      • Коефіцієнт варіації: {cv:.3f}")
            if cv < 0.1:
                print(f"        - Низька варіабельність (стабільний ряд)")
                print(f"        - Прогноз буде точнішим")
            elif cv < 0.3:
                print(f"        - Помірна варіабельність")
            else:
                print(f"        - Висока варіабельність (волатільний)")
                print(f"        - Прогноз буде менш точним, потрібні складніші моделі")

        print("\n2. МІЖРЯДОВІ ЗАЛЕЖНОСТІ:")
        if corr_results and 'top_correlations' in corr_results:
            top_corr = corr_results['top_correlations'][:3]
            for col1, col2, corr in top_corr:
                print(f"   • {col1} - {col2}: r={corr:.3f}")
                if abs(corr) > 0.8:
                    print(f"     - Дуже сильний зв'язок")
                    print(f"     - Ряди змінюються майже синхронно")
                elif abs(corr) > 0.5:
                    print(f"     - Помірний зв'язок")
                    print(f"     - Є спільні фактори впливу")
                else:
                    print(f"     - Слабкий зв'язок")
                    print(f"     - Ряди розвиваються незалежно")

        print("\n3. КЛАСТЕРНА СТРУКТУРА:")
        if cluster_results and 'kmeans_clusters' in cluster_results:
            clusters = cluster_results['kmeans_clusters']
            names = cluster_results['series_names']
            distances = cluster_results['distances']
            n_clusters = len(set(clusters))

            print(f"   • Виявлено {n_clusters} кластери схожих рядів")

            # Аналіз компактності кластерів
            avg_dist = np.mean(list(distances.values()))
            print(f"   • Середня відстань між рядами: {avg_dist:.4f}")

            for i in range(n_clusters):
                members = [names[j] for j in range(len(names)) if clusters[j] == i]
                print(f"     Група {i + 1}: {', '.join(members)}")

                # Аналіз кластера
                if len(members) == 1:
                    print(f"     - Унікальна поведінка, відрізняється від інших")
                elif len(members) >= len(names) / 2:
                    print(f"     - Домінуючий кластер, типова поведінка")
                else:
                    print(f"     - Схожа динаміка в межах групи")

        print("\n4. ЯКІСТЬ СИНТЕТИЧНИХ ДАНИХ:")
        if validations:
            # Середня кореляція
            avg_correlation = np.mean([v['correlation'] for v in validations.values()])
            print(f"   • Середня кореляція реальних/синтетичних: {avg_correlation:.4f}")

            if avg_correlation > 0.9:
                print(f"     - Відмінна якість відтворення (>0.9)")
            elif avg_correlation > 0.7:
                print(f"     - Хороша якість відтворення (0.7-0.9)")
            elif avg_correlation > 0.5:
                print(f"     - Задовільна якість (0.5-0.7)")
            else:
                print(f"     - Потребує покращення моделі (<0.5)")

            # Тест Колмогорова-Смирнова
            passed_ks = sum(1 for v in validations.values() if v['ks_test'][1] > 0.05)
            total = len(validations)
            print(f"   • Тест Колмогорова-Смирнова: {passed_ks}/{total} ({passed_ks / total * 100:.0f}%) пройшли")

            if passed_ks == total:
                print(f"     - Всі синтетичні ряди статистично не відрізняються від реальних")
            elif passed_ks > total / 2:
                print(f"     - Більшість синтетичних рядів адекватні")
            else:
                print(f"     - Синтетичні дані потребують калібрування")

            # Найкраща/найгірша модель
            best_series = max(validations.items(), key=lambda x: x[1]['correlation'])
            worst_series = min(validations.items(), key=lambda x: x[1]['correlation'])

            print(f"   • Найкраща модель: {best_series[0]} (r={best_series[1]['correlation']:.4f})")
            print(f"   • Найгірша модель: {worst_series[0]} (r={worst_series[1]['correlation']:.4f})")

            if best_series[1]['correlation'] - worst_series[1]['correlation'] > 0.3:
                print(f"     - Велика різниця в якості - складність рядів відрізняється")
            else:
                print(f"     - Однорідна якість синтезу для всіх рядів")

def main():
    """Точка входу програми"""
    try:
        system = TimeSeriesAnalysisSystem()
        system.run_full_analysis()
    except KeyboardInterrupt:
        print("\n\nПрограму перервано користувачем")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n✗ КРИТИЧНА ПОМИЛКА: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()