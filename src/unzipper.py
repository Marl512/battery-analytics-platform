from pathlib import Path
import zipfile

def unzip_all(raw_data_folder: Path):
    zip_files = list(raw_data_folder.glob("*.zip"))

    if not zip_files:
        print(f"ℹ В папке {raw_data_folder} zip-файлов не обнаружено, разархивирование не требуется.")
        return

    for zip_path in zip_files:
        extract_to = zip_path.with_suffix('')  # Папка с именем без .zip

        if extract_to.exists():
            print(f"✔ Архив {zip_path.name} уже распакован в {extract_to}, пропускаю.")
            continue

        print(f"Распаковываю архив {zip_path.name} в {extract_to}...")
        extract_to.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)

        print(f"✔ Архив {zip_path.name} успешно распакован.")

if __name__ == "__main__":
    # Предполагаем, что src — это папка, вызов идёт из неё, корень проекта — на уровень выше
    project_root = Path(__file__).parent.parent.resolve()
    raw_data_dir = project_root / 'data' / 'raw'

    unzip_all(raw_data_dir)
