import requests
import json
import pandas as pd
import os
import logging
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import copy
import argparse
from mappings.column_mapper import transform_dataframe

IST = ZoneInfo("Asia/Kolkata")

LOG_FILE = "logs/api_historical.log"
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

def ist_converter(*args):
    return datetime.now(IST).timetuple()

logging.Formatter.converter = ist_converter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("API-HISTORICAL")

def load_payload_config(path="payload_details.json"):
    with open(path, "r") as f:
        return json.load(f)

CONFIG = load_payload_config()

API_URL = CONFIG["api"]["url"]
HEADERS = CONFIG["api"]["headers"]
HIST_BASE = CONFIG["api"]["historical_payload"]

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
    r = requests.post(API_URL, json=payload, headers=HEADERS)
    r.raise_for_status()
    return r.json()

def json_to_df(data):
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

    cols = sorted([c for c in df.columns if c != "Date"])
    return df[["Date"] + cols]

def run_historical_from_json(input_json_path: str):
    with open(input_json_path, "r") as f:
        req = json.load(f)

    mn = str(req["mn"])
    plant_id = req["plant_id"]
    start_time = req["start_time"]
    end_time = req["end_time"]

    csv_path = f"{plant_id}.csv"

    logger.info(f"[PLANT={plant_id}] Historical run started")
    logger.info(f"[PLANT={plant_id}] MN used for API call (hidden)")
    logger.info(f"[PLANT={plant_id}] Time range: {start_time} → {end_time}")

    payload = copy.deepcopy(HIST_BASE)
    payload.update({
        "MN": [mn],
        "start_time": start_time,
        "end_time": end_time
    })

    data = fetch_historical(payload)

    df = json_to_df(data)
    logger.info(f"[PLANT={plant_id}] Raw rows fetched: {len(df)}")

    df = bucketize_15_minutes(df)
    df = transform_dataframe(df, plant_id)

    if df.empty:
        logger.warning(f"[PLANT={plant_id}] No data after transformation")
        return

    logger.info(f"Date details on an api hit: Start = {df.head(1)['Date'].iloc[0]}, End = {df.tail(1)['Date'].iloc[0]}")
    if not os.path.exists(csv_path):
        df = df.sort_values(by='Date', ascending=True)
        df.to_csv(csv_path, index=False)
        logger.info(
            f"[PLANT={plant_id}] CSV created | "
            f"File={plant_id}.csv | Rows={len(df)}"
        )
        return

    old_dates = pd.read_csv(csv_path, usecols=["Date"], parse_dates=["Date"])
    df = df[~df["Date"].isin(old_dates["Date"])]

    if not df.empty:
        df = df.sort_values(by='Date', ascending=True)
        df.to_csv(csv_path, mode="a", header=False, index=False)
        logger.info(
            f"[PLANT={plant_id}] Historical append | AddedRows={len(df)}"
        )
    else:
        logger.info(f"[PLANT={plant_id}] No new rows to append")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Historical backfill using JSON input (plant-based schema)"
    )

    json_file="mappings/historical_input.json"
    run_historical_from_json(json_file)