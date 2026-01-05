import hashlib
import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict

import duckdb
import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")


class DataLakeConfig:
    """Конфигурация для Data Lake"""
    def __init__(self):
        project_root = Path(__file__).resolve().parent.parent
        self.raw_path = str(project_root / "data" / "raw")
        self.bronze_path = str(project_root / "data" / "bronze")
        self.silver_path = str(project_root / "data" / "silver")
        self.gold_path = str(project_root / "data" / "gold")
        self.sampling_rate = 1  # Гц
        self.ml_config = {
            "soh_prediction_horizon": 10,
            "min_cycle_points": 10
        }


class BatteryDataLake:
    """
    Многоуровневое хранилище данных для аккумуляторов.
    Реализует архитектуру медвежьих шкур (bronze-silver-gold).
    """

    def __init__(self, config: DataLakeConfig):
        self.config = config

        # Создание директорий
        for path in [config.raw_path, config.bronze_path,
                     config.silver_path, config.gold_path]:
            Path(path).mkdir(parents=True, exist_ok=True)

    def store_raw_data(self, df: pd.DataFrame, source: str = "simulator",
                       battery_id: str = None) -> str:
        """
        Сохранение сырых данных в RAW слой.

        Args:
            df: Данные с датчиков
            source: Источник данных
            battery_id: Идентификатор батареи

        Returns:
            Путь к сохраненному файлу
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Определение battery_id
        if battery_id:
            df['battery_id'] = battery_id
        elif 'battery_id' not in df.columns:
            # Генерация ID на основе хеша данных
            data_hash = hashlib.md5(pd.util.hash_pandas_object(df).values).hexdigest()[:8]
            df['battery_id'] = f"battery_{data_hash}"

        battery_id = df['battery_id'].iloc[0]

        # Партиционирование по батарее и дате
        date_str = datetime.now().strftime("%Y%m%d")
        filename = f"battery_id={battery_id}/date={date_str}/{timestamp}_{source}.parquet"

        raw_path = Path(self.config.raw_path) / filename
        raw_path.parent.mkdir(parents=True, exist_ok=True)

        # Сохранение в Parquet с компрессией
        df.to_parquet(
            raw_path,
            engine='pyarrow',
            compression='snappy',
            index=False
        )

        # Логирование метаданных
        self._log_metadata(raw_path, df, "raw")

        print(f"📥 RAW: сохранено {len(df)} записей -> {raw_path}")
        return str(raw_path)

    def ingest_raw_csv(self, csv_path: Path, source: str = "external",
                       battery_id: str = None) -> Optional[str]:
        """
        Загружает CSV из raw, переименовывает колонки согласно стандарту,
        преобразует время и сохраняет в parquet в слой RAW.

        Args:
            csv_path: Путь к CSV файлу
            source: Источник данных
            battery_id: Идентификатор батареи

        Returns:
            Путь к сохраненному файлу
        """
        try:
            df = pd.read_csv(csv_path)
            if df.empty:
                print(f"⚠️ Пустой CSV пропущен: {csv_path}")
                return None

            # Маппинг колонок из вашего CSV в наш стандарт
            column_mapping = {
                "time/s": "timestamp_seconds",
                "Ecell/V": "voltage_v",
                "<I>/mA": "current_ma",
                "cycle number": "cycle_number",
                "control/V": "control_voltage_v",
                "control/mA": "control_current_ma",
                "Q discharge/mA.h": "q_discharge_mah",
                "Q charge/mA.h": "q_charge_mah"
            }

            # Применяем только существующие колонки
            existing_columns = {k: v for k, v in column_mapping.items() if k in df.columns}
            df = df.rename(columns=existing_columns)

            # Обрабатываем timestamp: преобразуем секунды в datetime
            if "timestamp_seconds" in df.columns:
                start_datetime = pd.Timestamp.now()
                df["timestamp"] = start_datetime + pd.to_timedelta(df["timestamp_seconds"], unit='s')

            # Конвертируем ток из mA в A
            if "current_ma" in df.columns:
                df["current_a"] = df["current_ma"] / 1000.0
                df.drop(columns=["current_ma"], inplace=True)

            if "control_current_ma" in df.columns:
                df["control_current_a"] = df["control_current_ma"] / 1000.0
                df.drop(columns=["control_current_ma"], inplace=True)

            # Конвертируем емкость из mA.h в A.h
            if "q_discharge_mah" in df.columns:
                df["q_discharge_ah"] = df["q_discharge_mah"] / 1000.0

            if "q_charge_mah" in df.columns:
                df["q_charge_ah"] = df["q_charge_mah"] / 1000.0

            # Добавляем battery_id
            battery_id = battery_id or csv_path.stem.replace("_", "").replace("-", "")
            df['battery_id'] = battery_id

            date_str = datetime.now().strftime("%Y%m%d")  # или извлечь дату из данных, если есть

            filename = f"battery_id={battery_id}/date={date_str}/{csv_path.stem}_{source}.parquet"
            raw_path = Path(self.config.raw_path) / filename

            if raw_path.exists():
                print(f"⚠️ Файл RAW уже существует, пропускаем: {raw_path}")
                return str(raw_path)

            raw_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(raw_path, engine='pyarrow', compression='snappy', index=False)

            self._log_metadata(raw_path, df, "raw")

            print(f"📥 RAW: сохранено {len(df)} записей -> {raw_path}")
            return str(raw_path)

        except Exception as e:
            print(f"❌ Ошибка при загрузке CSV {csv_path}: {e}")
            return None

    def process_to_bronze(self, raw_path: str) -> Optional[str]:
        """
        Обработка данных в Bronze слой:
        1. Валидация
        2. Дедупликация
        3. Базовая очистка
        4. Расчет производных метрик
        """
        raw_path_obj = Path(raw_path)

        # Формируем путь в Bronze (сохраняем структуру директорий)
        rel_path = raw_path_obj.relative_to(self.config.raw_path)
        bronze_path = Path(self.config.bronze_path) / rel_path

        if bronze_path.exists():
            print(f"⚠️ Файл BRONZE уже существует, пропускаем: {bronze_path}")
            return str(bronze_path)

        try:
            # Чтение сырых данных
            df = pd.read_parquet(raw_path)

            # Валидация физических пределов
            df = self._validate_physical_limits(df)

            # Проверка обязательных колонок
            required_cols = ['voltage_v', 'current_a', 'timestamp', 'cycle_number']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"⚠️ Пропускаем {raw_path}: отсутствуют колонки {missing_cols}")
                return None

            # Приводим timestamp к datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])

            # Сортировка по времени
            df = df.sort_values('timestamp')

            # Дедупликация
            df = df.drop_duplicates(subset=['timestamp'], keep='first')

            # Заполняем пропуски медианой по числовым колонкам
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            for col in numerical_cols:
                if df[col].isnull().any():
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)

            # Очистка от выбросов
            df = self._remove_outliers(df)

            # Расчет дополнительных метрик
            df = self._calculate_derived_metrics(df)

            # Сохранение в Bronze
            bronze_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(bronze_path, engine='pyarrow', compression='snappy', index=False)

            # Логирование метаданных
            self._log_metadata(bronze_path, df, "bronze")

            print(f"🔄 BRONZE: обработано {len(df)} записей -> {bronze_path}")
            return str(bronze_path)

        except Exception as e:
            print(f"❌ Ошибка при обработке Bronze {raw_path}: {e}")
            return None

    def process_to_silver(self, battery_id: str, start_date: str = None,
                          end_date: str = None) -> Optional[str]:
        """
        Сохранение аналитических признаков в Silver слой без версионирования.
        """
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')

        pattern = f"{self.config.bronze_path}/battery_id={battery_id}/date=*/*.parquet"

        try:
            with duckdb.connect() as conn:
                query = f"""
                    SELECT *
                    FROM read_parquet('{pattern}', hive_partitioning=1)
                """
                df = conn.execute(query).df()

            if df.empty:
                print(f"⚠️ Нет данных для {battery_id}")
                return None

            cycle_features = self._extract_cycle_features(df)
            time_features = self._extract_time_features(df)
            physics_features = self._extract_physics_features(df)

            # Удаление дублей колонок между фичами
            time_features = time_features.drop(columns=set(cycle_features.columns).intersection(time_features.columns), errors='ignore')
            physics_features = physics_features.drop(columns=set(cycle_features.columns).intersection(physics_features.columns), errors='ignore')
            physics_features = physics_features.drop(columns=set(time_features.columns).intersection(physics_features.columns), errors='ignore')

            silver_df = pd.concat([cycle_features, time_features, physics_features], axis=1)

            # Фиксированный путь без даты/версий
            silver_path = Path(self.config.silver_path) / f"battery_id={battery_id}" / "features.parquet"
            silver_path.parent.mkdir(parents=True, exist_ok=True)

            silver_df.to_parquet(silver_path, engine='pyarrow', compression='snappy', index=False)
            self._log_metadata(silver_path, silver_df, "silver")

            print(f"📊 SILVER: сохранено {len(silver_df)} циклов -> {silver_path}")
            return str(silver_path)

        except Exception as e:
            print(f"❌ Ошибка в Silver для {battery_id}: {e}")
            return None

    def process_to_gold(self, battery_ids: Optional[List[str]] = None) -> Optional[str]:
        """
        Объединение всех Silver данных в один Gold DataFrame без версионирования.
        """
        if battery_ids is None:
            silver_dir = Path(self.config.silver_path)
            battery_ids = [p.name.split('=')[1] for p in silver_dir.glob("battery_id=*")]

        all_features = []
        for battery_id in battery_ids:
            silver_file = Path(self.config.silver_path) / f"battery_id={battery_id}" / "features.parquet"
            if silver_file.exists():
                df = pd.read_parquet(silver_file)
                df['battery_id'] = battery_id  # контроль на случай отсутствия столбца
                all_features.append(df)

        if not all_features:
            print("⚠️ Нет данных в Silver для создания Gold")
            return None

        gold_df = pd.concat(all_features, ignore_index=True)
        gold_df = self._prepare_ml_targets(gold_df)

        gold_dir = Path(self.config.gold_path) / "battery_features"
        gold_dir.mkdir(parents=True, exist_ok=True)
        gold_file = gold_dir / "features.parquet"

        gold_df.to_parquet(gold_file, engine='pyarrow', compression='snappy', index=False)
        self._log_metadata(gold_file, gold_df, "gold")

        print(f"🏆 GOLD: сохранено {len(gold_df)} записей -> {gold_file}")
        return str(gold_file)

    def _validate_physical_limits(self, df: pd.DataFrame) -> pd.DataFrame:
        """Валидация физических пределов измерений"""
        masks = []

        # Валидация напряжения
        if 'voltage_v' in df.columns:
            masks.append(df['voltage_v'].between(1.5, 5.0))

        # Валидация тока (в Амперах)
        if 'current_a' in df.columns:
            masks.append(df['current_a'].between(-50, 50))

        # Валидация температуры (если есть)
        if 'temperature_c' in df.columns:
            masks.append(df['temperature_c'].between(-30, 100))

        # Валидация SOC (если есть)
        if 'soc_percent' in df.columns:
            masks.append(df['soc_percent'].between(0, 100))

        # Валидация SOH (если есть)
        if 'soh_percent' in df.columns:
            masks.append(df['soh_percent'].between(0, 100))

        if masks:
            mask = pd.concat(masks, axis=1).all(axis=1)
            invalid_count = len(df) - mask.sum()
            if invalid_count > 0:
                print(f"⚠️ Удалено {invalid_count} невалидных записей")
            return df[mask].copy()

        return df

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Удаление статистических выбросов"""
        # Обработка выбросов методом IQR
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['cycle_number', 'timestamp_seconds', 'timestamp']

        for col in numeric_cols:
            if col in exclude_cols or df[col].nunique() <= 1:
                continue

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            if IQR > 0:  # Избегаем деления на 0
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

        # Дополнительно: Z-score для ключевых колонок
        key_cols = ['voltage_v', 'current_a']
        for col in key_cols:
            if col in df.columns and df[col].std() > 0:
                z_scores = np.abs(stats.zscore(df[col], nan_policy='omit'))
                df = df[z_scores < 3]  # Удаляем выбросы > 3 sigma

        return df

    def _calculate_derived_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Расчет производных метрик"""
        if len(df) > 1:
            # Производная напряжения по времени (dV/dt)
            if 'voltage_v' in df.columns:
                time_diff = df['timestamp'].diff().dt.total_seconds()
                if time_diff.sum() > 0:
                    df['dv_dt'] = df['voltage_v'].diff() / time_diff

            # Производная температуры
            if 'temperature_c' in df.columns:
                time_diff = df['timestamp'].diff().dt.total_seconds()
                if time_diff.sum() > 0:
                    df['dtemp_dt'] = df['temperature_c'].diff() / time_diff

            # Мощность
            if 'voltage_v' in df.columns and 'current_a' in df.columns:
                df['power_w'] = df['voltage_v'] * df['current_a']

                # Энергия (интеграл мощности)
                time_diff = df['timestamp'].diff().dt.total_seconds().fillna(0)
                df['energy_wh'] = (df['power_w'] * time_diff / 3600).cumsum()

            # Расчет SOC если есть данные о заряде/разряде
            if 'q_charge_ah' in df.columns and 'q_discharge_ah' in df.columns:
                df['net_capacity_ah'] = df['q_charge_ah'] - df['q_discharge_ah']

                # Простое приближение SOC
                if df['net_capacity_ah'].max() - df['net_capacity_ah'].min() > 0:
                    soc_min = 0
                    soc_max = 100
                    df['soc_percent'] = (
                            (df['net_capacity_ah'] - df['net_capacity_ah'].min()) /
                            (df['net_capacity_ah'].max() - df['net_capacity_ah'].min()) *
                            (soc_max - soc_min) + soc_min
                    ).clip(0, 100)

        return df

    def _extract_cycle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Извлечение признаков на уровне цикла"""
        cycle_features = []

        for cycle_num in sorted(df['cycle_number'].unique()):
            cycle_data = df[df['cycle_number'] == cycle_num]

            # Пропускаем циклы с малым количеством данных
            min_points = self.config.ml_config.get('min_cycle_points', 10)
            if len(cycle_data) < min_points:
                continue

            # Базовые признаки
            features = {
                'cycle_number': cycle_num,
                'battery_id': cycle_data['battery_id'].iloc[0] if 'battery_id' in cycle_data.columns else 'unknown',
                'chemistry': cycle_data['chemistry'].iloc[0] if 'chemistry' in cycle_data.columns else 'Li-ion',
                'date': cycle_data['timestamp'].iloc[
                    0].date() if 'timestamp' in cycle_data.columns else pd.Timestamp.now().date(),

                # Статистики по напряжению
                'voltage_mean': cycle_data['voltage_v'].mean() if 'voltage_v' in cycle_data.columns else np.nan,
                'voltage_std': cycle_data['voltage_v'].std() if 'voltage_v' in cycle_data.columns else np.nan,
                'voltage_min': cycle_data['voltage_v'].min() if 'voltage_v' in cycle_data.columns else np.nan,
                'voltage_max': cycle_data['voltage_v'].max() if 'voltage_v' in cycle_data.columns else np.nan,
                'voltage_range': (cycle_data['voltage_v'].max() - cycle_data['voltage_v'].min())
                if 'voltage_v' in cycle_data.columns else np.nan,

                # Статистики по току
                'current_mean': cycle_data['current_a'].mean() if 'current_a' in cycle_data.columns else np.nan,
            }

            # Ток заряда/разряда
            if 'current_a' in cycle_data.columns:
                charge_data = cycle_data[cycle_data['current_a'] > 0]
                discharge_data = cycle_data[cycle_data['current_a'] < 0]

                features['charge_current_mean'] = charge_data['current_a'].mean() if not charge_data.empty else 0
                features['discharge_current_mean'] = discharge_data[
                    'current_a'].mean() if not discharge_data.empty else 0
                features['charge_time_ratio'] = len(charge_data) / len(cycle_data) if len(cycle_data) > 0 else 0

            # Температурные признаки
            if 'temperature_c' in cycle_data.columns:
                features['temp_mean'] = cycle_data['temperature_c'].mean()
                features['temp_max'] = cycle_data['temperature_c'].max()
                features['temp_min'] = cycle_data['temperature_c'].min()
                features['temp_gradient'] = cycle_data['temperature_c'].max() - cycle_data['temperature_c'].min()

            # Временные характеристики
            if 'timestamp' in cycle_data.columns:
                cycle_duration = (cycle_data['timestamp'].iloc[-1] - cycle_data['timestamp'].iloc[0]).total_seconds()
                features['cycle_duration_s'] = cycle_duration

                # Для зарядки/разрядки
                if 'current_a' in cycle_data.columns:
                    charge_mask = cycle_data['current_a'] > 0
                    discharge_mask = cycle_data['current_a'] < 0

                    if charge_mask.any():
                        charge_time = (cycle_data[charge_mask]['timestamp'].iloc[-1] -
                                       cycle_data[charge_mask]['timestamp'].iloc[0]).total_seconds()
                        features['charge_time_s'] = charge_time

                    if discharge_mask.any():
                        discharge_time = (cycle_data[discharge_mask]['timestamp'].iloc[-1] -
                                          cycle_data[discharge_mask]['timestamp'].iloc[0]).total_seconds()
                        features['discharge_time_s'] = discharge_time

            # Энергетические признаки
            if 'energy_wh' in cycle_data.columns and 'current_a' in cycle_data.columns:
                charge_energy = cycle_data[cycle_data['current_a'] > 0]['energy_wh'].sum()
                discharge_energy = cycle_data[cycle_data['current_a'] < 0]['energy_wh'].sum()

                features['energy_charged_wh'] = charge_energy
                features['energy_discharged_wh'] = abs(discharge_energy)

                if charge_energy > 0:
                    features['energy_efficiency'] = abs(discharge_energy) / charge_energy
                else:
                    features['energy_efficiency'] = np.nan

            # Кулоновская эффективность
            if 'current_a' in cycle_data.columns:
                total_charge = cycle_data[cycle_data['current_a'] > 0]['current_a'].sum()
                total_discharge = cycle_data[cycle_data['current_a'] < 0]['current_a'].sum()

                if total_charge != 0:
                    features['coulombic_efficiency'] = abs(total_discharge) / total_charge
                else:
                    features['coulombic_efficiency'] = np.nan

            # SOH если есть
            if 'soh_percent' in cycle_data.columns:
                features['soh_start'] = cycle_data['soh_percent'].iloc[0]
                features['soh_end'] = cycle_data['soh_percent'].iloc[-1]
                features['soh_degradation'] = features['soh_start'] - features['soh_end']

            cycle_features.append(features)

        return pd.DataFrame(cycle_features)

    def _extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Извлечение временных признаков"""
        # Для упрощения возвращаем пустой DataFrame
        # В реальной реализации можно добавить Fourier transforms, autocorrelation и т.д.
        return pd.DataFrame()

    def _extract_physics_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Извлечение физических признаков из электрохимии"""
        physics_features = []

        for cycle_num in sorted(df['cycle_number'].unique()):
            cycle_data = df[df['cycle_number'] == cycle_num]

            if len(cycle_data) < 2:
                continue

            features = {
                'cycle_number': cycle_num,
            }

            # Производные напряжения
            if 'dv_dt' in cycle_data.columns:
                features['dv_dt_max'] = cycle_data['dv_dt'].max()
                features['dv_dt_min'] = cycle_data['dv_dt'].min()
                features['dv_dt_mean'] = cycle_data['dv_dt'].mean()

            # Производные температуры
            if 'dtemp_dt' in cycle_data.columns:
                features['dtemp_dt_max'] = cycle_data['dtemp_dt'].max()
                features['dtemp_dt_mean'] = cycle_data['dtemp_dt'].mean()

            # Внутреннее сопротивление (оценочное)
            if 'voltage_v' in cycle_data.columns and 'current_a' in cycle_data.columns:
                # Простая оценка: ΔV/ΔI
                voltage_range = cycle_data['voltage_v'].max() - cycle_data['voltage_v'].min()
                current_range = cycle_data['current_a'].max() - cycle_data['current_a'].min()

                if current_range != 0:
                    features['estimated_internal_resistance'] = voltage_range / current_range
                else:
                    features['estimated_internal_resistance'] = np.nan

            physics_features.append(features)

        return pd.DataFrame(physics_features)

    def _prepare_ml_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Подготовка целевых переменных для ML"""
        if 'soh_end' not in df.columns or df.empty:
            return df

        horizon = self.config.ml_config.get('soh_prediction_horizon', 10)

        df = df.sort_values(['battery_id', 'cycle_number'])

        # Создание lag-признаков
        for lag in [1, 5, 10, 20]:
            df[f'soh_lag_{lag}'] = df.groupby('battery_id')['soh_end'].shift(lag)

        # Целевая переменная: SOH через horizon циклов
        df[f'soh_future_{horizon}'] = df.groupby('battery_id')['soh_end'].shift(-horizon)

        # Бинарная целевая: нуждается ли в замене через horizon циклов?
        df[f'needs_replacement_{horizon}'] = (df[f'soh_future_{horizon}'] < 80).astype(int)

        # Тренд деградации
        if 'soh_degradation' in df.columns:
            df['degradation_trend'] = df.groupby('battery_id')['soh_degradation'].rolling(window=5,
                                                                                          min_periods=1).mean().values

        return df

    def _log_metadata(self, filepath: Path, df: pd.DataFrame, layer: str):
        """Логирование метаданных"""
        metadata = {
            'filepath': str(filepath),
            'layer': layer,
            'timestamp': datetime.now().isoformat(),
            'records': len(df),
            'battery_id': df['battery_id'].iloc[0] if 'battery_id' in df.columns else 'unknown',
            'columns': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
        }

        metadata_path = filepath.parent / "metadata.json"

        # Загрузка существующих метаданных
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    existing_metadata = json.load(f)
            except:
                existing_metadata = []
        else:
            existing_metadata = []

        # Добавление новых метаданных
        existing_metadata.append(metadata)

        # Сохранение
        with open(metadata_path, 'w') as f:
            json.dump(existing_metadata, f, indent=2, default=str)

    def process_pipeline(self, csv_path: Path = None, df: pd.DataFrame = None,
                         battery_id: str = None) -> Dict[str, str]:
        """
        Полный конвейер обработки данных.

        Args:
            csv_path: Путь к CSV файлу (опционально)
            df: DataFrame с данными (опционально)
            battery_id: Идентификатор батареи

        Returns:
            Словарь с путями к обработанным данным
        """
        results = {}

        # Шаг 1: Ингестирование данных
        if csv_path:
            raw_path = self.ingest_raw_csv(csv_path, battery_id=battery_id)
        elif df is not None:
            raw_path = self.store_raw_data(df, battery_id=battery_id)
        else:
            raise ValueError("Необходимо указать csv_path или df")

        if not raw_path:
            return results

        results['raw'] = raw_path

        # Шаг 2: Обработка в Bronze
        bronze_path = self.process_to_bronze(raw_path)
        if bronze_path:
            results['bronze'] = bronze_path

            # Извлекаем battery_id из пути
            battery_id = None
            for part in Path(bronze_path).parts:
                if part.startswith('battery_id='):
                    battery_id = part.split('=')[1]
                    break

            if battery_id:
                # Шаг 3: Обработка в Silver
                silver_path = self.process_to_silver(battery_id)
                if silver_path:
                    results['silver'] = silver_path

                    # Шаг 4: Обработка в Gold
                    gold_path = self.process_to_gold([battery_id])
                    if gold_path:
                        results['gold'] = gold_path

        return results


if __name__ == "__main__":
    config = DataLakeConfig()
    data_lake = BatteryDataLake(config)

    raw_dir = Path(config.raw_path)

    # Рекурсивный поиск всех CSV файлов в raw_dir и поддиректориях
    csv_files = list(raw_dir.rglob("*.csv"))

    print(f"Найдено CSV-файлов для обработки: {len(csv_files)}")

    battery_ids_processed = set()

    for csv_path in csv_files:
        print(f"\nОбработка файла: {csv_path}")
        results = data_lake.process_pipeline(csv_path=csv_path)

        if 'bronze' in results:
            # Извлекаем battery_id из пути бронзового файла
            bronze_path = Path(results['bronze'])
            # Ищем в частях пути папку с battery_id=...
            battery_id = None
            for part in bronze_path.parts:
                if part.startswith('battery_id='):
                    battery_id = part.split('=')[1]
                    break
            if battery_id:
                battery_ids_processed.add(battery_id)

    if battery_ids_processed:
        print(f"\nСоздаём финальные витрины GOLD для батарей: {battery_ids_processed}")
        data_lake.process_to_gold(battery_ids=list(battery_ids_processed))
    else:
        print("Нет обработанных батарей для создания GOLD слоя.")