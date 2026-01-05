import sys
from pathlib import Path
from urllib.parse import urlparse

import requests
from tqdm import tqdm

# Чтобы импортировать config.py из родительской папки
sys.path.append(str(Path(__file__).parent.parent))

from config import ProjectConfig

def get_project_root() -> Path:
    """
    Возвращает корень проекта - на уровень выше папки src
    """
    return Path(__file__).parent.parent.resolve()

CONFIG_PATH = get_project_root() / "config" / "config.yaml"

def safe_filename_from_url(url: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name
    return name if name else "downloaded_file"

def download_file(url: str, dest_folder: Path) -> Path | None:
    dest_folder.mkdir(parents=True, exist_ok=True)
    filename = safe_filename_from_url(url)
    filepath = dest_folder / filename

    if filepath.exists():
        print(f"✔ Файл уже существует, пропускаю загрузку: {filepath}")
        return filepath

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        chunk_size = 1024

        with open(filepath, "wb") as f, tqdm(
            total=total_size, unit="iB", unit_scale=True, desc=filename
        ) as progress_bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    size = f.write(chunk)
                    progress_bar.update(size)
        print(f"✔ Загружено: {filepath}")
        return filepath

    except Exception as e:
        print(f"❌ Ошибка загрузки {url}: {e}")
        return None

def load_datasets(config: ProjectConfig):
    urls = config.data_source.dataset_urls or []
    root = get_project_root()
    dest_folder = root / (config.storage.raw_path or "data/raw")

    print(f"Начинаем загрузку {len(urls)} файлов в папку {dest_folder}")

    downloaded_files = []
    for url in urls:
        filepath = download_file(url, dest_folder)
        if filepath:
            downloaded_files.append(filepath)

    print(f"Всего успешно загружено: {len(downloaded_files)} файла(ов)")
    return downloaded_files

if __name__ == "__main__":
    config = ProjectConfig.load_from_yaml(path=CONFIG_PATH)
    load_datasets(config)
