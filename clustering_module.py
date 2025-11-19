"""
Модуль кластеризації часових рядів
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import euclidean
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class TimeSeriesClusterer:
    """Клас для кластеризації часових рядів"""

    def cluster_analysis(self, data_dict):
        """
        Кластеризація часових рядів

        Parameters:
        -----------
        data_dict : dict
            Словник {назва: часовий_ряд}

        Returns:
        --------
        dict : результати кластеризації
        """
        print(f"\nКЛАСТЕРИЗАЦІЯ ЧАСОВИХ РЯДІВ")

        series_names = list(data_dict.keys())
        series_data = []

        for name in series_names:
            series = data_dict[name]
            if isinstance(series, pd.Series):
                series = series.values
            series_data.append(series)

        # Вирівнювання довжин
        min_len = min(len(s) for s in series_data)
        series_matrix = np.array([s[:min_len] for s in series_data])

        # Стандартизація
        scaler = StandardScaler()
        series_scaled = scaler.fit_transform(series_matrix)

        # 1. K-MEANS
        n_clusters = min(3, len(series_names))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(series_scaled)

        print(f"\n1. K-MEANS КЛАСТЕРИЗАЦІЯ:")
        print(f"   Кількість кластерів: {n_clusters}")
        for i in range(n_clusters):
            members = [series_names[j] for j in range(len(series_names)) if clusters[j] == i]
            print(f"   Кластер {i+1}: {', '.join(members)}")

        # 2. ІЄРАРХІЧНА КЛАСТЕРИЗАЦІЯ
        linkage_matrix = linkage(series_scaled, method='ward')

        print(f"\n2. ІЄРАРХІЧНА КЛАСТЕРИЗАЦІЯ:")
        print(f"   Метод: Ward")
        print(f"   Linkage матриця побудована")

        # 3. ЕВКЛІДОВІ ВІДСТАНІ
        distances = {}
        for i in range(len(series_names)):
            for j in range(i+1, len(series_names)):
                dist = euclidean(series_scaled[i], series_scaled[j])
                distances[f"{series_names[i]}-{series_names[j]}"] = dist

        print(f"\n3. ЕВКЛІДОВІ ВІДСТАНІ:")
        for pair, dist in sorted(distances.items(), key=lambda x: x[1])[:5]:
            print(f"   {pair}: {dist:.4f}")

        return {
            'kmeans_clusters': clusters,
            'linkage_matrix': linkage_matrix,
            'distances': distances,
            'series_names': series_names
        }