# config.py

import os
from typing import List, Optional, Tuple
from enum import Enum
from pydantic import BaseModel, Field, field_validator
import yaml


class BatteryChemistry(str, Enum):
    LFP = "LFP"
    NMC = "NMC"
    LCO = "LCO"
    NCA = "NCA"


class DataSourceType(str, Enum):
    SYNTHETIC = "synthetic"
    PUBLIC_DATASET = "public"
    LAB_API = "lab_api"
    CSV_FILES = "csv_files"


class SensorConfig(BaseModel):
    voltage_precision: float = Field(0.001, ge=0.0)
    current_precision: float = Field(0.01, ge=0.0)
    temperature_precision: float = Field(0.1, ge=0.0)
    sampling_interval: float = Field(1.0, gt=0.0)
    voltage_range: Tuple[float, float] = Field((2.0, 5.0))
    current_range: Tuple[float, float] = Field((-100.0, 100.0))
    temperature_range: Tuple[float, float] = Field((-30.0, 100.0))

    @field_validator('voltage_range')
    def validate_voltage_range(cls, v):
        min_v, max_v = v
        if min_v >= max_v or min_v < 0:
            raise ValueError("Invalid voltage range: min must be >= 0 and less than max")
        return v


class DataSourceConfig(BaseModel):
    source_type: DataSourceType = Field(DataSourceType.PUBLIC_DATASET)
    dataset_urls: Optional[List[str]] = Field(default_factory=lambda: [
        # Прямые ссылки на реальные датасеты
        "https://zenodo.org/records/6405084/files/Dataset_3_NCM_NCA_battery.zip?download=1"
    ])
    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    csv_directory: Optional[str] = "data/external"
    csv_pattern: Optional[str] = "*.csv"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    delimiter: str = ","
    encoding: str = "utf-8"


class BatteryConfig(BaseModel):
    battery_id: str = Field(..., min_length=1)
    manufacturer: Optional[str] = "Unknown"
    model: Optional[str] = "Unknown"
    chemistry: BatteryChemistry
    nominal_capacity_ah: float = Field(..., gt=0.0)
    nominal_voltage: float = Field(..., gt=0.0)
    max_charge_voltage: float = Field(4.2, gt=0.0)
    min_discharge_voltage: float = Field(2.5, gt=0.0)
    test_temperature: float = 25.0
    charge_rate: float = 1.0
    discharge_rate: float = 1.0

    @field_validator('max_charge_voltage')
    def validate_max_charge_voltage(cls, v, info):
        nominal_voltage = info.data.get('nominal_voltage')
        if nominal_voltage is not None and v <= nominal_voltage:
            raise ValueError("max_charge_voltage must be greater than nominal_voltage")
        return v


class StorageConfig(BaseModel):
    raw_path: str = "data/raw"
    processed_path: str = "data/processed"
    features_path: str = "data/features"
    models_path: str = "models"
    storage_format: str = "parquet"
    compression: str = "snappy"
    enable_versioning: bool = True
    versions_to_keep: int = 5
    metadata_db: str = "metadata/catalog.db"


class MLConfig(BaseModel):
    model_config = {"protected_namespaces": ()}  # for avoiding warnings on model_type

    soh_prediction_horizon: int = Field(100, gt=0)
    target_soh_threshold: float = 80.0
    model_type: str = "xgboost"
    train_test_split: float = Field(0.2, gt=0.0, lt=1.0)
    random_seed: int = 42
    anomaly_detection_enabled: bool = True
    contamination: float = Field(0.05, ge=0.0, le=0.5)


class ProjectConfig(BaseModel):
    project_name: str = "Battery Analytics Platform"
    description: str = "Analysis and prognosis of lithium-ion batteries"
    batteries: List[BatteryConfig]
    data_source: DataSourceConfig = DataSourceConfig()
    sensors: SensorConfig = SensorConfig()
    storage: StorageConfig = StorageConfig()
    ml: MLConfig = MLConfig()
    log_level: str = "INFO"
    debug_mode: bool = False

    def save_to_yaml(self, path: str = "config/config.yaml") -> None:
        import yaml
        import os

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(mode="json"), f, allow_unicode=True)
        print(f"Config saved to {path}")

    @classmethod
    def load_from_yaml(cls, path: str = "config/config.yaml"):
        import yaml
        if not os.path.exists(path):
            print(f"Config file '{path}' not found. Creating default config...")
            cfg = cls.get_default_config()
            cfg.save_to_yaml(path)
            return cfg
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    @classmethod
    def get_default_config(cls):
        return cls(
            batteries=[
                BatteryConfig(
                    battery_id="BAT001",
                    manufacturer="Panasonic",
                    model="NCR18650B",
                    chemistry=BatteryChemistry.NMC,
                    nominal_capacity_ah=3.2,
                    nominal_voltage=3.6,
                    max_charge_voltage=4.2,
                    min_discharge_voltage=2.5,
                    test_temperature=25.0,
                    charge_rate=1.0,
                    discharge_rate=1.0,
                )
            ]
        )


if __name__ == "__main__":
    cfg = ProjectConfig.get_default_config()
    cfg.save_to_yaml()