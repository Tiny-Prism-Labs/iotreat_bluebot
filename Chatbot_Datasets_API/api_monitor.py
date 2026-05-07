import requests
import json
import pandas as pd
import re
import time
import os
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from pathlib import Path

from mappings.column_mapper import transform_dataframe

DATABASE_BASE_DIR = "/mnt/bluebotdatabases/"
MN_CONFIG = DATABASE_BASE_DIR + "database/user_db.json"

IST = ZoneInfo("Asia/Kolkata")
BUCKET_SECONDS = 15 * 60

LOG_FILE = "logs/api_monitor.log"
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

def ist_converter(*args):
    return datetime.now(IST).timetuple()

logging.Formatter.converter = ist_converter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("API-MONITOR")

def load_payload_config(path="payload_details.json"):
    with open(path, "r") as f:
        return json.load(f)

def load_mn_config(path=MN_CONFIG):
    with open(path, "r") as f:
        cfg = json.load(f)

    plants = cfg.get("plants", [])
    databases = cfg.get("databases", [])

    plant_db_map = {
        db["plant_id"]: db["database_location"]
        for db in databases
    }

    mn_map = {}

    for plant in plants:
        if plant.get("status", "").lower() != "active":
            continue

        plant_id = plant["plant_id"]
        mn = str(plant["mn"])

        if plant_id not in plant_db_map:
            continue

        mn_map[mn] = {
            "plant_id": plant_id,
            "master_csv": str(DATABASE_BASE_DIR + plant_db_map[plant_id])
        }
    if not mn_map:
        raise RuntimeError("No ACTIVE MNs found")

    return mn_map

CONFIG = load_payload_config()
MN_MAP = load_mn_config()

API_URL = CONFIG["api"]["url"]
HEADERS = CONFIG["api"]["headers"]
HIST_BASE = CONFIG["api"]["historical_payload"]
LIVE_BASE = CONFIG["api"]["live_payload"]
START_TIME = CONFIG["api"]["start_time"]
END_TIME = CONFIG["api"]["end_time"]

logger.info(
    f"CONFIG LOADED | MNs={len(MN_MAP)} | Bucket={BUCKET_SECONDS}s | TZ=IST"
)

def natural_key(col):
    return [int(x) if x.isdigit() else x for x in re.findall(r"\d+|\D+", col)]

def seconds_to_next_15min_boundary():
    now = time.time()
    wait = BUCKET_SECONDS - (now % BUCKET_SECONDS)
    return int(wait)

def next_boundary_time():
    return datetime.now(IST) + timedelta(seconds=seconds_to_next_15min_boundary())

def ensure_parent(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def bucketize_15_minutes(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["Date_15min"] = df["Date"].dt.floor("15min")

    return (
        df.sort_values("Date")
          .drop_duplicates(subset=["Date_15min"], keep="first")
          .drop(columns=["Date_15min"])
          .reset_index(drop=True)
    )

def fetch_historical(payload):
    hit_time = datetime.now(IST)
    logger.info(f"[HIST] API HIT @ {hit_time} | MN={payload.get('MN')}")
    r = requests.post(API_URL, json=payload, headers=HEADERS)
    r.raise_for_status()
    return r.json()

def fetch_live(payload):
    hit_time = datetime.now(IST)
    logger.info(f"[LIVE] API HIT @ {hit_time} | MN={payload.get('MN')}")
    r = requests.post(API_URL, json=payload, headers=HEADERS)
    if r.status_code != 200:
        logger.warning(f"[LIVE] API FAILED | Status={r.status_code}")
        return None
    return r.json()

def hist_json_to_df(data):
    rows, dates = [], []

    for item in data.get("data", []):
        pkt = item.get("packet_info", {})
        if "MM" in pkt and "DT" in pkt:
            rows.append(pkt["MM"])
            dates.append(datetime.fromtimestamp(pkt["DT"]))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["Date"] = dates

    cols = sorted([c for c in df.columns if c != "Date"], key=natural_key)
    return df[["Date"] + cols]

def live_json_to_df(data):
    rows, dates = [], []

    for item in data.get("data", []):
        if "MM" in item and "DT" in item:
            rows.append(item["MM"])
            dates.append(datetime.fromtimestamp(item["DT"]))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["Date"] = dates

    cols = sorted([c for c in df.columns if c != "Date"], key=natural_key)
    return df[["Date"] + cols]

def load_cumulative_columns(json_path, plant_id):
    with open(json_path, "r") as f:
        data = json.load(f)

    for plant in data.get("plants", []):
        if plant.get("plant_id") == plant_id:
            return plant.get("cumulative_columns", [])

    return []

def build_historical_all_mn():
    logger.info("HISTORICAL INGESTION STARTED")

    for mn, cfg in MN_MAP.items():
        try:
            csv_path = cfg["master_csv"]

            if os.path.exists(csv_path):
                logger.info(f"[MN={mn}] CSV EXISTS → SKIPPED")
                continue

            payload = copy.deepcopy(HIST_BASE)
            payload.update({
                "MN": [mn],
                "start_time": START_TIME,
                "end_time": END_TIME
            })

            data = fetch_historical(payload)

            df = hist_json_to_df(data)
            df = bucketize_15_minutes(df)
            df = transform_dataframe(df, cfg["plant_id"])


            date_col = "Date"
            bucket_minutes = 15
            half_window = bucket_minutes / 2

            cumulative_cols = load_cumulative_columns(
                    json_path="cumulative_json/102_output.json",
                    plant_id=cfg["plant_id"]
                        )

            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(date_col).reset_index(drop=True)

            for col in cumulative_cols:
                df[f"{col}_cumm"] = df[col]

                continuous_values = []

                for i, row in df.iterrows():
                    ts = row[date_col]
                    curr_val = row[col]

                    prev_day_ts = ts - pd.Timedelta(days=1)

                    window_start = prev_day_ts - pd.Timedelta(minutes=half_window)
                    window_end   = prev_day_ts + pd.Timedelta(minutes=half_window)

                    window_rows = df[
                        (df[date_col] >= window_start) &
                        (df[date_col] <= window_end)
                    ]

                    if not window_rows.empty:
                        prev_val = window_rows[col].iloc[-1]

                    else:
                        fallback_rows = df[df[date_col] < window_start]

                        if fallback_rows.empty:
                            continuous_values.append(None)
                            continue

                        prev_val = fallback_rows[col].iloc[-1]

                    continuous_values.append(max(curr_val - prev_val, 0))

                df[col] = continuous_values

            ensure_parent(csv_path)
            df.to_csv(csv_path, index=False)

            logger.info(
                f"[MN={mn}] HIST COMPLETE | Rows={len(df)} | CSV={csv_path}"
            )

        except Exception:
            logger.exception(f"[MN={mn}] HIST FAILED")

def process_live_mn(mn, cfg):
    try:
        csv_path = cfg["master_csv"]
        date_col = "Date"
        bucket_minutes = 15
        half_window = bucket_minutes / 2

        payload = copy.deepcopy(LIVE_BASE)
        payload["MN"] = [mn]

        data = fetch_live(payload)
        if not data:
            return

        df = live_json_to_df(data)
        df = bucketize_15_minutes(df)
        df = transform_dataframe(df, cfg["plant_id"])

        if df.empty:
            logger.info(f"[MN={mn}] NO NEW LIVE DATA")
            return

        ensure_parent(csv_path)

        df[date_col] = pd.to_datetime(df[date_col])
        if os.path.exists(csv_path):
            old_dates = pd.read_csv(
                csv_path,
                usecols=[date_col],
                parse_dates=[date_col]
            )
            df = df[~df[date_col].isin(old_dates[date_col])]

        if df.empty:
            logger.info(f"[MN={mn}] DUPLICATE DATA → SKIPPED")
            return

        cumulative_cols = load_cumulative_columns(
            json_path="cumulative_json/102_output.json",
            plant_id=cfg["plant_id"]
        )

        for col in cumulative_cols:
            df[f"{col}_cumm"] = df[col]

        prev_df = pd.DataFrame()

        if os.path.exists(csv_path):
            prev_df = pd.read_csv(
                csv_path,
                usecols=[date_col] + [f"{c}_cumm" for c in cumulative_cols],
                parse_dates=[date_col]
            )

            min_live_ts = df[date_col].min()
            prev_df = prev_df[
                prev_df[date_col] >= (min_live_ts - pd.Timedelta(days=2))
            ].sort_values(date_col)

        for col in cumulative_cols:
            results = []

            for _, row in df.iterrows():
                ts = row[date_col]
                curr_val = row[col]

                prev_day_ts = ts - pd.Timedelta(days=1)
                window_start = prev_day_ts - pd.Timedelta(minutes=half_window)
                window_end   = prev_day_ts + pd.Timedelta(minutes=half_window)

                window_rows = prev_df[
                    (prev_df[date_col] >= window_start) &
                    (prev_df[date_col] <= window_end)
                ]

                if not window_rows.empty:
                    prev_val = window_rows[f"{col}_cumm"].iloc[-1]
                else:
                    fallback_rows = prev_df[prev_df[date_col] < window_start]
                    if fallback_rows.empty:
                        results.append(None)
                        continue
                    prev_val = fallback_rows[f"{col}_cumm"].iloc[-1]

                results.append(max(curr_val - prev_val, 0))

            df[col] = results

        if not os.path.exists(csv_path):
            df.to_csv(csv_path, index=False)
        else:
            df.to_csv(csv_path, mode="a", header=False, index=False)

        logger.info(f"[MN={mn}] APPENDED | Rows={len(df)}")

    except Exception:
        logger.exception(f"[MN={mn}] LIVE FAILED")

def live_monitor():
    logger.info("LIVE MONITOR STARTED")

    while True:
        wait_seconds = seconds_to_next_15min_boundary()
        next_hit = next_boundary_time()

        logger.info(
            f"WAITING | Next API HIT @ {next_hit} | In {wait_seconds}s"
        )
        time.sleep(wait_seconds)

        logger.info("LIVE CYCLE STARTED")

        with ThreadPoolExecutor(max_workers=min(5, len(MN_MAP))) as executor:
            futures = [
                executor.submit(process_live_mn, mn, cfg)
                for mn, cfg in MN_MAP.items()
            ]

            for f in as_completed(futures):
                f.result()

if __name__ == "__main__":
    logger.info("API MONITOR SERVICE STARTED")
    build_historical_all_mn()
    live_monitor()