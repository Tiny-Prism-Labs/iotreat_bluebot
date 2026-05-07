import json
import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger("API-MONITOR")

# DATABASE_BASE_DIR = "/mnt/bluebotdatabases/"
SCHEMA_PATH = Path(__file__).parent / "mn_schema.json"

with open(SCHEMA_PATH, "r") as f:
    PLANT_SCHEMAS = json.load(f)

def _get_schema_for_plant(plant_id: int):
    plant_key = str(plant_id)

    cfg = PLANT_SCHEMAS.get(plant_key) or PLANT_SCHEMAS.get("default")
    if not cfg:
        return None, None

    version = cfg.get("active_version")
    schema = cfg.get("versions", {}).get(version)

    return version, schema


def transform_dataframe(df: pd.DataFrame, plant_id: int) -> pd.DataFrame:
    if df.empty:
        return df

    version, schema = _get_schema_for_plant(plant_id)

    if not schema:
        logger.warning(f"[PLANT={plant_id}] No schema found → keeping all columns")
        return df

    required = list(schema.keys())
    missing = set(required) - set(df.columns)

    if missing:
        logger.warning(
            f"[PLANT={plant_id} | schema={version}] Missing columns: {sorted(missing)}"
        )

    selected = [c for c in required if c in df.columns]

    out_df = df[["Date"] + selected].copy()
    out_df.rename(columns=schema, inplace=True)

    logger.info(
        f"[PLANT={plant_id}] Schema applied | version={version} | "
        f"SelectedCols={len(selected)}"
    )

    return out_df
