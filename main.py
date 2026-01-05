# main.py
import sys
from pathlib import Path
import time
import importlib.util


def load_module(module_name, file_path):
    """Динамически загружает модуль из файла"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def ask_confirmation(step_name: str) -> bool:
    """Запрашивает подтверждение у пользователя"""
    response = input(f"\n{step_name} (y/n): ").strip().lower()
    return response in ['y', 'yes', 'да', 'д']


def run_step(step_name: str, module_path, function_name=None, *args, **kwargs):
    """Запускает этап с временной меткой"""
    print(f"\n{'=' * 50}")
    print(f"Запуск: {step_name}")
    print(f"{'=' * 50}")

    start_time = time.time()
    try:
        # Загружаем модуль
        module_name = Path(module_path).stem
        module = load_module(module_name, module_path)

        if function_name:
            # Если указана функция для запуска
            func = getattr(module, function_name)
            result = func(*args, **kwargs)
        else:
            # Если нужно просто импортировать (например, для config)
            result = module

        elapsed = time.time() - start_time
        print(f"✓ {step_name} завершено за {elapsed:.2f} секунд")
        return result
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"✗ Ошибка в {step_name} через {elapsed:.2f} секунд: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    print("🚀 Запуск Battery Analytics Platform")
    print("=" * 50)

    # Определяем пути к файлам
    project_root = Path(__file__).parent
    src_path = project_root / "src"

    # Проверяем существование папок
    (project_root / "data").mkdir(exist_ok=True)
    (project_root / "config").mkdir(exist_ok=True)

    # 1. CONFIG - загрузка конфигурации
    print("\n" + "=" * 50)
    print("ШАГ 1: Конфигурация проекта")
    print("=" * 50)

    config_module = run_step("Загрузка конфигурации",
                             src_path / "config.py")

    if config_module:
        # Получаем конфигурацию
        config_path = project_root / "config" / "config.yaml"
        try:
            config = config_module.ProjectConfig.load_from_yaml(path=config_path)
            print(f"Конфигурация загружена из: {config_path}")
        except Exception as e:
            print(f"Ошибка загрузки конфигурации: {e}")
            print("Создаем конфигурацию по умолчанию...")
            config = config_module.ProjectConfig.get_default_config()
            config.save_to_yaml(str(config_path))

        print(f"Проект: {config.project_name}")
        print(f"Описание: {config.description}")
        print(f"Батареи в конфигурации: {len(config.batteries)}")
    else:
        print("Не удалось загрузить конфигурацию. Используем значения по умолчанию.")
        config = None

    # 2. DATA LOADER - загрузка данных из интернета
    print("\n" + "=" * 50)
    print("ШАГ 2: Загрузка данных")
    print("=" * 50)

    if ask_confirmation("Загрузить датасеты из интернета?"):
        if config and hasattr(config, 'data_source') and config.data_source.dataset_urls:
            print("\nСписок URL для загрузки:")
            for url in config.data_source.dataset_urls:
                print(f"  - {url}")

            # Запускаем data_loader
            downloaded_files = run_step("Загрузка данных",
                                        src_path / "data_loader.py",
                                        "load_datasets",
                                        config)
            if downloaded_files:
                print(f"Загружено файлов: {len(downloaded_files)}")
        else:
            print("⚠ В конфигурации нет URL для загрузки или конфигурация не загружена")
    else:
        print("Пропускаем загрузку данных")

    # 3. UNZIPPER - распаковка архивов
    print("\n" + "=" * 50)
    print("ШАГ 3: Распаковка архивов")
    print("=" * 50)

    raw_data_dir = project_root / "data" / "raw"
    if raw_data_dir.exists():
        if ask_confirmation("Разархивировать ZIP файлы?"):
            run_step("Распаковка архивов",
                     src_path / "unzipper.py",
                     "unzip_all",
                     raw_data_dir)
        else:
            print("Пропускаем распаковку архивов")
    else:
        print(f"⚠ Папка raw данных не найдена: {raw_data_dir}")
        print("Создаем папку...")
        raw_data_dir.mkdir(parents=True, exist_ok=True)

    # 4. DATA LAKE - обработка данных
    print("\n" + "=" * 50)
    print("ШАГ 4: Обработка данных (bronze-silver-gold)")
    print("=" * 50)

    if ask_confirmation("Запустить обработку данных через Data Lake?"):
        # Сначала загружаем модуль data_lake
        data_lake_module = run_step("Инициализация Data Lake",
                                    src_path / "data_lake.py")

        if data_lake_module:
            # Инициализируем Data Lake
            dl_config = data_lake_module.DataLakeConfig()
            data_lake_instance = data_lake_module.BatteryDataLake(dl_config)

            # Ищем CSV файлы в raw директории
            csv_files = list(raw_data_dir.rglob("*.csv"))

            if csv_files:
                print(f"\nНайдено CSV файлов: {len(csv_files)}")
                for csv_file in csv_files[:5]:  # Показываем первые 5
                    print(f"  - {csv_file.relative_to(raw_data_dir)}")
                if len(csv_files) > 5:
                    print(f"  ... и еще {len(csv_files) - 5} файлов")

                # Обрабатываем каждый CSV через pipeline
                battery_ids_processed = set()
                for csv_path in csv_files:
                    print(f"\nОбработка: {csv_path.name}")
                    results = data_lake_instance.process_pipeline(csv_path=csv_path)

                    if results and 'bronze' in results:
                        # Извлекаем battery_id для создания общего gold слоя
                        import re
                        bronze_path = Path(results['bronze'])
                        match = re.search(r'battery_id=([^/]+)', str(bronze_path))
                        if match:
                            battery_ids_processed.add(match.group(1))

                # Создаем финальный gold слой
                if battery_ids_processed and ask_confirmation("Создать финальный GOLD слой?"):
                    print(f"Создаем GOLD слой для батарей: {list(battery_ids_processed)}")
                    gold_path = data_lake_instance.process_to_gold(list(battery_ids_processed))
                    if gold_path:
                        print(f"GOLD слой создан: {gold_path}")
            else:
                print("⚠ CSV файлы не найдены для обработки")
                print("Вы можете:")
                print("  1. Загрузить данные из интернета (шаг 2)")
                print("  2. Поместить CSV файлы вручную в папку data/raw/")
    else:
        print("Пропускаем обработку данных")

    # 5. ANALYSIS - анализ данных
    print("\n" + "=" * 50)
    print("ШАГ 5: Анализ данных (EDA)")
    print("=" * 50)

    gold_path = project_root / "data" / "gold" / "battery_features" / "features.parquet"
    if ask_confirmation("Провести анализ данных (EDA)?"):
        if gold_path.exists():
            # Загружаем модуль analysis
            analysis_module = run_step("Загрузка модуля анализа",
                                       src_path / "analysis.py")

            if analysis_module:
                import pandas as pd
                print(f"Загружаем данные из: {gold_path}")

                try:
                    df = pd.read_parquet(gold_path)
                    print(f"Загружено записей: {len(df)}")
                    print(f"Колонки: {list(df.columns)[:10]}...")  # Показываем первые 10 колонок

                    # Создаем экземпляры классов анализа
                    explorer = analysis_module.DataExplorer(df)
                    quality_checker = analysis_module.DataQualityChecker(df)

                    # Запускаем EDA
                    if ask_confirmation("Показать статистики данных?"):
                        explorer.summary_stats()

                    if ask_confirmation("Построить графики распределений?"):
                        # Выбираем только числовые колонки для визуализации
                        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
                        if numeric_cols:
                            print(f"Визуализируем {min(len(numeric_cols), 9)} числовых колонок")
                            explorer.plot_distributions(columns=numeric_cols[:9])
                        else:
                            print("Нет числовых колонок для визуализации")

                    if ask_confirmation("Анализ выбросов?"):
                        explorer.outlier_report()

                    if ask_confirmation("Проверить качество данных?"):
                        quality_checker.run_full_check()

                except Exception as e:
                    print(f"Ошибка при загрузке данных для анализа: {e}")
        else:
            print(f"⚠ Файл для анализа не найден: {gold_path}")
            print("Сначала нужно запустить обработку данных (шаг 4)")
    else:
        print("Пропускаем анализ данных")

    # Завершение
    print("\n" + "=" * 50)
    print("✅ Все этапы завершены!")
    print("=" * 50)

    # Показываем структуру проекта
    if ask_confirmation("Показать структуру проекта?"):
        print("\nСтруктура проекта:")
        for path in sorted(project_root.rglob("*")):
            depth = len(path.relative_to(project_root).parts)
            if depth <= 3:  # Ограничиваем глубину
                indent = "  " * (depth - 1)
                if path.is_file():
                    print(f"{indent}{path.name}")
                else:
                    if depth <= 3:  # Показываем папки до глубины 3
                        print(f"{indent}{path.name}/")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Программа прервана пользователем")
    except Exception as e:
        print(f"\n\n❌ Критическая ошибка: {e}")
        import traceback

        traceback.print_exc()