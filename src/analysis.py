import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class DataExplorer:
    """
    Класс для исследовательского анализа данных (EDA) и визуализации.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        # Заменяем бесконечные значения на NaN
        self.df.replace([np.inf, -np.inf], np.nan, inplace=True)
        pd.options.mode.chained_assignment = None  # Отключаем предупреждения SettingWithCopyWarning

        # Попытка привести 'date' к datetime, если есть
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'], errors='coerce')

    def summary_stats(self):
        """
        Выводит базовые статистические метрики и информацию о пропусках.
        """
        print("=== Общая информация по DataFrame ===")
        print(self.df.info())
        print("\n=== Статистические метрики по числовым колонкам ===")
        print(self.df.describe(include=[np.number]).T)
        print("\n=== Пропущенные значения по колонкам ===")
        print(self.df.isnull().sum())
        print("\n=== Кол-во уникальных значений по колонкам ===")
        print(self.df.nunique())

    def plot_distributions(self, columns=None, bins=50):
        """
        Визуализация распределений для указанных колонок.
        Если columns не указан – выводит для всех числовых.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()

        n_cols = 3
        n_rows = int(np.ceil(len(columns) / n_cols))

        plt.figure(figsize=(6 * n_cols, 6 * n_rows))  # Размер чуть уменьшил по высоте для баланса

        # Увеличиваем пространство между графиками
        plt.subplots_adjust(hspace=0.998, wspace=0.179)

        for i, col in enumerate(columns):
            ax = plt.subplot(n_rows, n_cols, i + 1)
            sns.histplot(self.df[col].dropna(), bins=bins, kde=True, ax=ax)

            # Заголовок ближе к графику (меньший pad)
            ax.set_title(f"Распределение {col}", pad=5)

            # Подписи осей ближе к осям
            ax.set_xlabel(col, labelpad=3)
            ax.set_ylabel('Частота', labelpad=3)

        plt.tight_layout()
        plt.show()

    def outlier_report(self, z_thresh=3):
        """
        Отчёт по возможным выбросам на основе Z-оценок для ключевых параметров.
        Возвращает DataFrame с информацией.
        """
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        report = []

        for col in numeric_cols:
            data = self.df[col].dropna()
            if len(data) < 10:
                continue
            mean = data.mean()
            std = data.std()
            z_scores = (data - mean) / std
            outliers = z_scores[np.abs(z_scores) > z_thresh]

            report.append({
                'feature': col,
                'n_outliers': len(outliers),
                'pct_outliers': 100 * len(outliers) / len(data),
                'min_outlier': outliers.min() if len(outliers) else np.nan,
                'max_outlier': outliers.max() if len(outliers) else np.nan
            })

        report_df = pd.DataFrame(report)
        print("Отчёт по выбросам:")
        print(report_df)
        return report_df


class DataQualityChecker:
    """
    Класс для проверки качества данных и базового мониторинга.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def check_missing_values(self, threshold=0):
        """
        Проверка и отчёт по пропущенным значениям.
        threshold — минимальный процент пропусков для сигнала.
        """
        missing_pct = self.df.isnull().mean() * 100
        problematic = missing_pct[missing_pct > threshold].sort_values(ascending=False)
        if problematic.empty:
            print("Пропусков нет выше заданного порога.")
        else:
            print(f"Колонки с пропусками более {threshold}%:")
            print(problematic)

    def check_duplicates(self, subset=None):
        """
        Проверка на дублированные записи.
        subset — список колонок для проверки (если None — все).
        """
        dup_count = self.df.duplicated(subset=subset).sum()
        print(f"Найдено дубликатов записей: {dup_count}")

    def validate_physical_ranges(self):
        """
        Проверка значений на допустимые физические диапазоны.
        Возвращает DataFrame с информацией о количестве и процентах выбросов.
        """
        # Актуализируем физические проверки под данные из вашего примера
        checks = {
            'voltage_mean': (1.5, 5.0),
            'current_mean': (-50, 50),
            'voltage_min': (1.5, 5.0),
            'voltage_max': (1.5, 5.0),
            'charge_current_mean': (-50, 50),
            'discharge_current_mean': (-50, 50),
            # добавьте новые колонки при необходимости
        }

        report = []
        total_rows = len(self.df)
        for col, (min_val, max_val) in checks.items():
            if col in self.df.columns:
                invalid_mask = ~self.df[col].between(min_val, max_val)
                n_invalid = invalid_mask.sum()
                report.append({
                    'feature': col,
                    'invalid_count': n_invalid,
                    'pct_invalid': n_invalid / total_rows * 100
                })

        report_df = pd.DataFrame(report)
        if report_df.empty:
            print("Все значения в проверяемых физических пределах.")
        else:
            print("Отчёт по валидации физических пределов:")
            print(report_df)
        return report_df

    def run_full_check(self):
        """
        Запускает полный набор проверок и визуально выводит ключевые метрики.
        """
        print("\n=== Проверка пропущенных значений ===")
        self.check_missing_values(threshold=0)

        print("\n=== Проверка дубликатов ===")
        self.check_duplicates()

        print("\n=== Проверка физических диапазонов ===")
        self.validate_physical_ranges()


# Использование
df = pd.read_parquet('data/gold/battery_features/features.parquet')
# или другой ваш файл с данными

# Создаём экземпляры классов
explorer = DataExplorer(df)
quality_checker = DataQualityChecker(df)

# Анализ данных
explorer.summary_stats()
explorer.plot_distributions()  # Скорректированно — увеличенные отступы, удалены лишние графики
explorer.outlier_report()

# Контроль качества данных
quality_checker.run_full_check()
