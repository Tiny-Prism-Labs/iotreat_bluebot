import pandas as pd
import json
from typing import List, Tuple


# ============================================================
# PROCESS MASTER CONFIG
# ============================================================
PROCESS_MASTER = {
    0:  {"name": "0 - Auto OFF",                                                    "color": "#000000"},
    1:  {"name": "1 - Feed in progress",                                             "color": "#FF0000"},
    2:  {"name": "2 - Feed complete and aeration in progress",                       "color": "#FFFF00"},
    3:  {"name": "3 - Aeration complete and settling in progress",                   "color": "#00B0F0"},
    4:  {"name": "4 - Settling complete and decant in progress",                     "color": "#92D050"},
    5:  {"name": "5 - Feed and aeration in progress",                                "color": "#7030A0"},
    6:  {"name": "6 - Decant complete",                                              "color": "#7B7B7B"},
    7:  {"name": "7 - Decant not yet started as FFT level in HIGH",                  "color": "#FFC000"},
    8:  {"name": "8 - Decant complete, Air mixing to EQT and SBR in progress",       "color": "#FFFFFF"},
    9:  {"name": "9 - Feed-1 in progress",                                           "color": "#C65911"},
    10: {"name": "10 - Reaeration in progress",                                       "color": "#3F6224"},
    11: {"name": "11 - Resettling in progress",                                       "color": "#002060"},
}

TIME_COLUMN_NAME = "date"       
ANCHOR_DATE = pd.Timestamp("2000-01-01")


def _build_gantt_for_col(df: pd.DataFrame, status_col: str) -> pd.DataFrame:
    """
    Given a pre-filtered dataframe (already has day / time_dt columns),
    build gantt segment rows for a single status column.
    """
    gantt_rows = []

    for day, day_df in df.groupby("day", sort=False):
        day_df = day_df.sort_values("time_dt").reset_index(drop=True)

        # Keep the real calendar date for this day label
        real_date = day_df[TIME_COLUMN_NAME].dt.normalize().iloc[0]

        prev_status = None
        start_time  = None

        for _, row in day_df.iterrows():
            status       = row[status_col]
            current_time = row["time_dt"]

            if status != prev_status:
                if prev_status is not None:
                    process_info = PROCESS_MASTER.get(int(prev_status), {})
                    gantt_rows.append({
                        "day":        day,
                        "date":       real_date.strftime("%Y-%m-%d"),
                        "status_col": status_col,
                        "Start":      start_time,
                        "End":        current_time,
                        "status_id":  int(prev_status),
                        "Process":    process_info.get("name",  "Unknown"),
                        "color":      process_info.get("color", "#CCCCCC"),
                    })
                start_time  = current_time
                prev_status = status

        # Close the last open segment
        if prev_status is not None:
            last_time    = day_df["time_dt"].iloc[-1] + pd.Timedelta(hours=1)
            process_info = PROCESS_MASTER.get(int(prev_status), {})
            gantt_rows.append({
                "day":        day,
                "date":       real_date.strftime("%Y-%m-%d"),
                "status_col": status_col,
                "Start":      start_time,
                "End":        last_time,
                "status_id":  int(prev_status),
                "Process":    process_info.get("name",  "Unknown"),
                "color":      process_info.get("color", "#CCCCCC"),
            })

    return pd.DataFrame(gantt_rows)


# ============================================================
# MAIN FUNCTION
# ============================================================
def handle_process_gantt(
    text:              str,
    result:            dict,
    date_range:        Tuple[str, str],        
    matches:           List[str],              
    database_location: str,                   
) -> dict:
    """
    Reads data from database_location, filters by date_range, builds
    Gantt blocks for every status column listed in `matches`, and returns
    a JSON-serialisable dict that a Node.js frontend can consume directly.

    Return shape
    ────────────
    {
      "type": "gantt",
      "title": <text>,
      "date_range": { "from": "YYYY-MM-DD", "to": "YYYY-MM-DD" },
      "process_master": { <id>: {"name": ..., "color": ...}, ... },
      "data": [
        {
          "gantt": [
            {
              "name":   "SBR 1 STATUS",          # the status column / track label
              "type":   "gantt",
              "days":   ["Day1", "Day2", ...],    # unique day labels in order
              "dates":  ["2026-02-01", ...],      # matching real dates
              "segments": [
                {
                  "day":       "Day1",
                  "date":      "2026-02-01",
                  "start":     "08:30",           # HH:MM (time only – anchor stripped)
                  "end":       "10:00",
                  "status_id": 1,
                  "process":   "Feed in progress",
                  "color":     "#FF0000"
                },
                ...
              ]
            },
            ...   # one entry per column in `matches`
          ]
        }
      ]
    }
    """

    date_range=result.get("date_range")
    from_date = date_range.get("from")
    to_date = date_range.get("to")
    df = pd.read_csv(database_location)
    df.columns = df.columns.str.lower().str.strip()          # ← normalise ALL column names
    df[TIME_COLUMN_NAME] = pd.to_datetime(df[TIME_COLUMN_NAME])
    df = df.sort_values(TIME_COLUMN_NAME).reset_index(drop=True)

    from_date = pd.Timestamp(from_date)
    to_date   = pd.Timestamp(to_date) + pd.Timedelta(days=1)   # inclusive end

    df = df[(df[TIME_COLUMN_NAME] >= from_date) & (df[TIME_COLUMN_NAME] < to_date)]

    if df.empty:
        return {
            "type":           "gantt",
            "title":          text,
            "date_range":     {"from": date_range[0], "to": date_range[1]},
            "process_master": {str(k): v for k, v in PROCESS_MASTER.items()},
            "data":           [{"gantt": []}],
            # "download_token": str(uuid.uuid4()),
            "result":         {},
            "status":         "success",
            "error":          "No data found for the specified date range.",
        }

    # ── 3. Create helper columns ──────────────────────────────────────────────
    df["date_only"] = df[TIME_COLUMN_NAME].dt.normalize()

    # Stable day labels sorted by calendar date
    unique_dates   = sorted(df["date_only"].unique())
    date_to_day    = {d: f"Day{i+1}" for i, d in enumerate(unique_dates)}
    df["day"]      = df["date_only"].map(date_to_day)

    df["time_only"] = df[TIME_COLUMN_NAME].dt.time
    df["time_dt"]   = df["time_only"].apply(
        lambda t: pd.Timestamp.combine(ANCHOR_DATE, t)
    )

    gantt_tracks = []

    for original_col in matches:
        col = original_col.lower().strip()         
        if col not in df.columns:
            continue  

        col_df = df[[TIME_COLUMN_NAME, "day", "date_only", "time_dt", col]].copy()
        gantt_df = _build_gantt_for_col(col_df, col)

        if gantt_df.empty:
            continue

        day_date_map = (
            gantt_df[["day", "date"]]
            .drop_duplicates()
            .sort_values("date")
        )
        x_dates      = day_date_map["date"].tolist()   # ["2026-02-01", ...]
        days_ordered = day_date_map["day"].tolist()    # ["Day1", ...]

        segments = []

        for _, seg in gantt_df.iterrows():
            start_ts: pd.Timestamp = seg["Start"]
            end_ts:   pd.Timestamp = seg["End"]

            segments.append({
                "day":       seg["day"],
                "date":      seg["date"],
                "start":     start_ts.strftime("%H:%M"),
                "end":       end_ts.strftime("%H:%M"),
                "status_id": seg["status_id"],
                "process":   f"{seg['Process']}",
                "color":     seg["color"],
            })

        gantt_tracks.append({
            "name":     original_col,
            "type":     "gantt",
            "x":        x_dates,
            "days":     days_ordered,
            "segments": segments,
        })
        # # ── segments keyed by day ─────────────────────────────────────────────
        # segments_by_day: dict = {day: [] for day in days_ordered}

        # for _, seg in gantt_df.iterrows():
        #     start_ts: pd.Timestamp = seg["Start"]
        #     end_ts:   pd.Timestamp = seg["End"]
        #     duration_min = int((end_ts - start_ts).total_seconds() / 60)

        #     segments_by_day[seg["day"]].append({
        #         "day":              seg["day"],
        #         "date":             seg["date"],
        #         "start":            start_ts.strftime("%H:%M"),
        #         "end":              end_ts.strftime("%H:%M"),
        #         "process":          seg["Process"],
        #         "color":            seg["color"],
        #     })

        # gantt_tracks.append({
        #     "name":     original_col,
        #     "type":     "gantt",
        #     "x":        x_dates,
        #     "days":     days_ordered,
        #     "segments": segments_by_day,
        # })

    # ── 5. Build result block — one entry per col, date_range only ───────────
    dr = {
        "from": f"{date_range['from']}",
        "to":   f"{date_range['to']}",
    }
    result_block = {
        original_col: [
            {
                "date_range": dr,
                "name":       "",
                "value":      "",
            }
        ]
        for original_col in matches
        if original_col.lower().strip() in df.columns
    }

    # ── 6. Assemble final response — old format restored ──────────────────────
    response = {
        # "type":  "gantt",
        # "title": text,
        # "date_range": {
        #     "from": from_date,
        #     "to":   to_date,
        # },
        # "process_master": {str(k): v for k, v in PROCESS_MASTER.items()},
        "data": [
            {
                "gantt": gantt_tracks
            }
        ],
        "result":         result_block,
        "status":         "success",
    }

    return response