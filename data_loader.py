"""
Модуль завантаження та підготовки даних
"""
import numpy as np
import pandas as pd
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """Клас для завантаження даних з різних джерел"""

    def __init__(self):
        self.data = None
        self.data_source = None

    def get_data_source(self):
        """Вибір джерела даних - ВИДАЛЕНО, тепер завжди обидва"""
        pass

    def parse_nbu_data(self):
        """Парсинг даних з API НБУ для 3 валют"""
        print("ПАРСИНГ ДАНИХ З API НБУ")

        currencies = {
            'USD': 840,
            'EUR': 978,
            'PLN': 985
        }

        end_date = datetime.now()
        start_date = end_date - pd.Timedelta(days=365)

        print(f"\nПеріод: {start_date.strftime('%Y-%m-%d')} - {end_date.strftime('%Y-%m-%d')}")

        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        all_data = {}

        for currency_name, currency_code in currencies.items():
            print(f"\nЗавантаження {currency_name}...")
            rates = []
            valid_dates = []

            for i, date in enumerate(dates):
                if i % 50 == 0:
                    print(f"  Прогрес: {i}/{len(dates)} днів")

                date_str = date.strftime('%Y%m%d')
                url = f'https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={currency_name}&date={date_str}&json'

                try:
                    response = requests.get(url, timeout=5)
                    if response.status_code == 200:
                        data = response.json()
                        if data and len(data) > 0:
                            rates.append(data[0]['rate'])
                            valid_dates.append(date)
                except:
                    continue

                if i % 10 == 0:
                    import time
                    time.sleep(0.1)

            all_data[currency_name] = rates
            print(f"  Отримано {len(rates)} записів")

        # Створення DataFrame
        min_len = min(len(v) for v in all_data.values())
        df = pd.DataFrame({
            'date': valid_dates[:min_len],
            'USD': all_data['USD'][:min_len],
            'EUR': all_data['EUR'][:min_len],
            'PLN': all_data['PLN'][:min_len]
        })

        self.data = df
        self.data_source = 'NBU_API'

        filename = 'lab4_parsed_nbu_data.csv'
        df.to_csv(filename, index=False, encoding='utf-8')
        print(f"\n Дані збережено: {filename}")

        return df

    def load_excel_dataset(self):
        """Завантаження DataSet з Excel"""
        print("ЗАВАНТАЖЕННЯ DATASET З EXCEL")

        filename = input("\nВведіть ім'я файлу (наприклад, Data_Set_8.xlsx): ").strip()

        try:
            # Спробуємо різні варіанти завантаження
            df = None

            # Варіант 1: стандартне завантаження
            try:
                df = pd.read_excel(filename)
                print(f"\n Завантажено файл: {filename}")
                print(f"  Розмір: {df.shape[0]} рядків, {df.shape[1]} колонок")
            except:
                pass

            # Варіант 2: пропустити перший рядок (якщо це заголовок таблиці)
            if df is None or df.select_dtypes(include=[np.number]).columns.size == 0:
                print("\nПробую альтернативний спосіб завантаження...")
                df = pd.read_excel(filename, header=1)
                print(f"  Розмір: {df.shape[0]} рядків, {df.shape[1]} колонок")

            # Варіант 3: якщо перші 2 рядки - заголовки
            if df.select_dtypes(include=[np.number]).columns.size == 0:
                print("\n Пробую з header=2...")
                df = pd.read_excel(filename, header=2)
                print(f"  Розмір: {df.shape[0]} рядків, {df.shape[1]} колонок")

            # Показати інформацію
            print(f"\n  Колонки: {list(df.columns)[:10]}...")  # Перші 10

            # Виявлення числових колонок
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            print(f"\n  Числові колонки: {numeric_cols}")

            # Якщо немає числових - спробуємо конвертувати
            if len(numeric_cols) == 0:
                print("\n Спроба конвертації колонок у числові...")

                for col in df.columns:
                    try:
                        # Спробуємо конвертувати
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                    except:
                        pass

                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                print(f"  Після конвертації: {numeric_cols}")

            # Показати перші рядки для розуміння структури
            if len(numeric_cols) == 0:
                print("\n Перші 3 рядки даних:")
                print(df.head(3).to_string())

                print("\n  Рекомендації:")
                print("    1. Перевірте, чи є числові дані у файлі")
                print("    2. Переконайтеся, що заголовки колонок у правильному рядку")
                print("    3. Можливо, потрібно очистити файл від порожніх рядків")

            # Обробка дат
            date_cols = [col for col in df.columns if 'date' in str(col).lower() or 'shipped' in str(col).lower()]

            if date_cols:
                print(f"\n  Колонки з датами: {date_cols}")
                date_col = date_cols[0]
                df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
                df = df.sort_values(date_col)
                df = df.reset_index(drop=True)

            self.data = df
            self.data_source = filename.replace('.xlsx', '').replace('.xls', '')

            return df

        except Exception as e:
            print(f"\nПомилка завантаження: {e}")
            import traceback
            traceback.print_exc()
            return None

    def prepare_time_series(self, df, source_type):
        """Підготовка часових рядів для аналізу"""
        print("\nПІДГОТОВКА ДАНИХ")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if source_type == '1':
            time_series_cols = ['USD', 'EUR', 'PLN']
            min_points = 50  # Для API НБУ
        else:
            print(f"\nДоступні числові колонки: {numeric_cols}")

            # Виключаємо ID та ZIP коди (не часові ряди)
            exclude_keywords = ['id', 'zip', 'postal', 'code']
            filtered_cols = [
                col for col in numeric_cols
                if not any(kw in col.lower() for kw in exclude_keywords)
            ]

            if len(filtered_cols) == 0:
                filtered_cols = numeric_cols

            time_series_cols = filtered_cols[:min(5, len(filtered_cols))]
            print(f"\nОбрані колонки: {time_series_cols}")
            min_points = 10  # Для Excel - менше вимог через маленьку кількість даних

        # Створення словника часових рядів
        time_series_dict = {}
        for col in time_series_cols:
            if col in df.columns:
                series = df[col].dropna()
                if len(series) >= min_points:
                    time_series_dict[col] = series
                    print(f"  {col}: {len(series)} точок")
                else:
                    print(f"  {col}: недостатньо даних ({len(series)} точок, потрібно >{min_points})")

        return time_series_dict
