"""CLI runner for Stage 1 ETL pipeline."""

from src.data.build_dataset import build_all_datasets

if __name__ == "__main__":
    build_all_datasets()
