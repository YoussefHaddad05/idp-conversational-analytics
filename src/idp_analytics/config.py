"""Typed configuration loaders for YAML configs and .env runtime settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_like: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to the repository root if it is not already absolute."""
    path = Path(path_like)
    return path if path.is_absolute() else root / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    resolved = resolve_path(path)
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file {resolved}, got {type(data).__name__}")
    return data


class ProjectInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "idp-conversational-analytics"
    seed: int = 42


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_raw: Path = Path("data/raw")
    data_processed: Path = Path("data/processed")
    data_splits: Path = Path("data/splits")
    data_samples: Path = Path("data/samples")
    labels_file: Path = Path("configs/labels.json")
    checkpoints_dir: Path = Path("checkpoints")
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports/figures")


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: str = "auto"
    num_workers: int = 2
    use_amp: bool = True


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class BaseConfig(BaseModel):
    """Typed representation of configs/base.yaml."""

    model_config = ConfigDict(extra="forbid")

    project: ProjectInfo = Field(default_factory=ProjectInfo)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class DatasetSourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "wildreceipt"
    archive_url: str = "https://download.openmmlab.com/mmocr/data/wildreceipt.tar"
    raw_dir: Path = Path("data/raw/wildreceipt")
    train_file: str = "train.txt"
    test_file: str = "test.txt"
    class_list_file: str = "class_list.txt"


class SplitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    splits_path: Path = Path("data/processed/splits_wildreceipt.json")
    split_mode: str = "official"
    val_ratio: float = 0.2
    seed: int = 42
    stratify_entities: list[str] = Field(
        default_factory=lambda: ["TIPS", "PROD_QUANTITY", "TEL", "SUBTOTAL"]
    )


class ReadingOrderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line_y_tolerance: int = 12


class PreprocessingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drop_tokens: list[str] = Field(default_factory=lambda: ["", "*"])
    drop_tag_ids: list[int] = Field(default_factory=lambda: [0])
    filter_placeholders: bool = True
    raw_bbox_space: str = "pixel"
    bbox_scale: int = 1000
    reading_order: ReadingOrderConfig = Field(default_factory=ReadingOrderConfig)
    bio_format: bool = True
    o_tag: str = "O"
    o_tag_id: int = 25
    raw_tag_to_entity: dict[int, str] = Field(
        default_factory=lambda: {
            0: "O",
            1: "STORE_NAME",
            2: "O",
            3: "STORE_ADDR",
            4: "O",
            5: "TEL",
            6: "O",
            7: "DATE",
            8: "O",
            9: "TIME",
            10: "O",
            11: "PROD_ITEM",
            12: "O",
            13: "PROD_QUANTITY",
            14: "O",
            15: "PROD_PRICE",
            16: "O",
            17: "SUBTOTAL",
            18: "O",
            19: "TAX",
            20: "O",
            21: "TIPS",
            22: "O",
            23: "TOTAL",
            24: "O",
            25: "O",
        }
    )


class DatasetOutputsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    processed_all: Path = Path("data/processed/wildreceipt_all.parquet")
    processed_train: Path = Path("data/processed/train.parquet")
    processed_val: Path = Path("data/processed/val.parquet")
    processed_test: Path = Path("data/processed/test.parquet")
    labels_path: Path = Path("configs/labels.json")
    audit_path: Path = Path("reports/wildreceipt_eda_audit.json")


class DatasetConfig(BaseModel):
    """Typed representation of configs/dataset.yaml."""

    model_config = ConfigDict(extra="forbid")

    dataset: DatasetSourceConfig = Field(default_factory=DatasetSourceConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    outputs: DatasetOutputsConfig = Field(default_factory=DatasetOutputsConfig)


class Settings(BaseSettings):
    """Environment-backed runtime settings loaded from .env and process env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"
    random_seed: int = 42
    device: str = "auto"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "idp_analytics"
    postgres_user: str = "idp_admin"
    postgres_password: str = "change_me_admin_password"
    postgres_readonly_user: str = "analytics_readonly"
    postgres_readonly_password: str = "change_me_readonly_password"

    database_url: str = (
        "postgresql+psycopg://idp_admin:change_me_admin_password@localhost:5432/idp_analytics"
    )
    database_readonly_url: str = (
        "postgresql+psycopg://analytics_readonly:change_me_readonly_password"
        "@localhost:5432/idp_analytics"
    )

    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection: str = "documents_chunks"

    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_timeout_seconds: float = 60.0
    llm_fallback_models: str = ""
    llm_fallback_provider: str = ""
    llm_fallback_model: str = ""
    llm_fallback_api_key: str = ""
    llm_fallback_base_url: str = ""
    ollama_base_url: str = "http://localhost:11434"

    active_ner_model: str = "layoutlmv3"
    active_ner_model_path: str = "./checkpoints/layoutlmv3/best"
    ner_confidence_threshold: float = 0.75

    ocr_engine: str = "paddleocr"
    ocr_fallback_engine: str = "easyocr"
    paddle_pdx_cache_home: str | None = None
    hf_token: str | None = None


def load_base_config(path: str | Path = "configs/base.yaml") -> BaseConfig:
    """Load and validate BaseConfig from YAML."""
    return BaseConfig.model_validate(load_yaml(path))


def load_dataset_config(path: str | Path = "configs/dataset.yaml") -> DatasetConfig:
    """Load and validate DatasetConfig from YAML."""
    return DatasetConfig.model_validate(load_yaml(path))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached environment Settings instance."""
    return Settings()
