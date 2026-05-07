import uuid
from io import BytesIO

from flask import Flask, request, jsonify, send_file
import pandas as pd
import numpy as np
import json, re, datetime
from typing import Optional, Tuple
from Chatbot_Analytics.intent_context_Extraction_multi_parameters import parse_query, load_column_aliases, BOOLEAN_FEEDBACK_TYPES
from Chatbot_Analytics.login_code import fetch_by_user_name, get_db_by_plant_id, validate_multi_plant_compare
from Chatbot_Analytics.sample_questions import sample_questions_details,get_questions_by_plant_id,load_data, get_questions_by_plant_id
from datetime import datetime
# from Chatbot_Analytics.process import handle_process_query
from Chatbot_Analytics.autocomplete_config_smart import WORD_PAIRS, DATE_SUGGESTIONS, TIME_SUGGESTIONS, INSTANT_SUGGESTIONS
from Chatbot_Analytics.process_gantt import handle_process_gantt, handle_process_query

import random
import json,os
from Chatbot_Analytics.intent_context_Extraction_multi_parameters import (
        load_column_aliases,
        BOOLEAN_FEEDBACK_TYPES,
    )

ANALYTICS_DIR = "/storage/"

DF_STORE = {}
app = Flask(__name__)

from flask_cors import CORS

CORS(app, resources={r"/*": {"origins": "*"}})
GANTT_CHART_PARAMETERS=["sbr 1 status","sbr 2 status"]

COMPARE_QUERY_FILE = "additional_static_json/compare_query.json"

def run_single_plant_prediction(plant_id, metric, date_range, aggregation="none", is_cumulative=None, text=""):
    """
    Full single-plant calculation — returns charts + aggregations identical to /predict.
    Uses direct CSV column matching (exact → partial).
    Skips individual metrics that don't exist — never fails the whole plant.
    Routes to cumulative function when is_cumulative flag is set for a metric.
    """
    if not isinstance(metric, list):
        metric = [metric]
    if not metric:
        return {"error": "No metric provided"}

    if is_cumulative is None:
        is_cumulative = []
    elif isinstance(is_cumulative, dict):
        is_cumulative = [k for k, v in is_cumulative.items() if v]
    cumulative_set = set(m.lower() for m in is_cumulative)

    if aggregation is None or aggregation == "none":
        aggregation_list = []
    elif isinstance(aggregation, str):
        aggregation_list = [aggregation]
    else:
        aggregation_list = list(aggregation)

    db = get_db_by_plant_id(plant_id)
    if not db:
        return {"error": f"No DB mapping for plant {plant_id}"}

    full_location = ANALYTICS_DIR + db.get("database_location","")
    df, date_col = load_dataset(csv_path=full_location)
    if df is None:
        return {"error": f"Cannot load dataset for plant {plant_id}"}

    df.columns = [c.lower() for c in df.columns]
    date_col = date_col.lower()
    csv_columns = df.columns.tolist()

    def find_csv_column(m, prefer_cumm=False):
        m_low = m.lower().strip()
        if prefer_cumm and (m_low + '_cumm') in csv_columns:
            return m_low + '_cumm'
        if m_low in csv_columns:
            return m_low
        for col in csv_columns:
            if m_low in col:
                return col
        for col in csv_columns:
            if len(col) > 4 and col in m_low:
                return col
        return None

    resolved_columns    = []
    available_metrics   = []
    available_cols      = []
    unavailable_metrics = []

    for m in metric:
        is_cumm = m.lower() in cumulative_set
        matched = find_csv_column(m, prefer_cumm=is_cumm)
        if matched:
            resolved_columns.append(matched)
            available_metrics.append(m)
            available_cols.append(matched)
        else:
            resolved_columns.append(None)
            unavailable_metrics.append(m)

    if not available_cols:
        return {"error": f"No matching columns for any metric in plant {plant_id}"}

    filtered_df, reason = filter_dataset_by_date(df, date_col, date_range)
    if filtered_df is None:
        try:
            df[date_col] = pd.to_datetime(df[date_col])
            actual_min = df[date_col].min().strftime("%Y-%m-%d %H:%M:%S")
            actual_max = df[date_col].max().strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            actual_min = actual_max = "unknown"
        return {
            "error":           reason,
            "requested_range": {"from": date_range.get("from"), "to": date_range.get("to")},
            "available_range": {"from": actual_min, "to": actual_max}
        }

    subset_df = filtered_df[[date_col] + available_cols].copy()

    is_cumulative_cols = {col: col.endswith('_cumm') for col in available_cols}
    any_cumulative = any(is_cumulative_cols.values())

    print(f"[multi_plant][plant {plant_id}] available_cols={available_cols}, any_cumulative={any_cumulative}")

    if any_cumulative:
        clean_metrics = [col[:-5] if col.endswith('_cumm') else m
                         for m, col in zip(available_metrics, available_cols)]
        is_cumulative_by_metric = {
            m: is_cumulative_cols.get(available_cols[i], False)
            for i, m in enumerate(clean_metrics)
        }

        effective_text = text if text else ' '.join(clean_metrics)

        charts, agg_result, _, _, _ = _compute_all_aggregations_cumulative(
            filtered_df,
            clean_metrics,
            aggregation_list,
            date_col,
            date_range,
            is_cumulative_by_metric,
            effective_text,
            False,
            None
        )
        print(f"[cumulative][plant {plant_id}] agg_result keys={list(agg_result.keys())}")

        remapped = {}
        known_base_cols = set()
        for m, col in zip(clean_metrics, available_cols):
            base = col[:-5] if col.endswith('_cumm') else col
            known_base_cols.add(base)
            if m in agg_result:
                remapped[base] = agg_result[m]
            elif col in agg_result:
                remapped[base] = agg_result[col]

        for key, val in agg_result.items():
            if key not in remapped and key not in known_base_cols:
                remapped[key] = val

        agg_result = remapped

        available_cols    = list(agg_result.keys())
        available_metrics = list(agg_result.keys())

    else:
        charts, chart_errors = _generate_all_charts(subset_df, available_cols, date_col)
        if chart_errors:
            print(f"[multi_plant][plant {plant_id}] Chart warnings: {chart_errors}")
        agg_result = _compute_all_aggregations(
            subset_df, available_cols, aggregation_list, date_col, date_range
        )

    agg_result = format_numeric_values(agg_result)

    return {
        "resolved_columns":    resolved_columns,
        "available_metrics":   available_metrics,
        "available_cols":      available_cols,
        "unavailable_metrics": unavailable_metrics,
        "row_count":           len(filtered_df),
        "charts": {
            "line":      charts.get("line", []),
            "bar":       charts.get("bar", []),
            "scatter":   charts.get("scatter", []),
            "histogram": charts.get("histogram", []),
            "heatmap":   charts.get("heatmap_chart", [])
        },
        "result": agg_result
    }

def _generate_question_suggestions(text, error_text, plant_id, date_flag=False, intent=None):
    """
    Generate alternative question suggestions when user query is invalid.
    """
    suggestions = []
    text_lower = text.lower()
    tokens = set(re.findall(r'\b\w+\b', text_lower))

    if intent == "boolean":
        SINGLE_WORD_TIME = {
            'today', 'yesterday', 'tomorrow',
            'last', 'this', 'next',
            'week', 'month', 'day', 'year',
            'monday', 'tuesday', 'wednesday',
            'thursday', 'friday', 'saturday', 'sunday',
            'am', 'pm', 'morning', 'afternoon', 'evening', 'night'
        }
        has_single_word_time = any(word in tokens for word in SINGLE_WORD_TIME)
        has_time_phrase = bool(re.search(r'\b(between|from)\b.*\b(to|and)\b', text_lower))
        has_date_info = has_single_word_time or has_time_phrase

        aggregation_words = []
        for synonyms in AGG_SYNONYMS.values():
            aggregation_words.extend(synonyms)
        has_aggregation = any(
            re.search(r'\b' + re.escape(w) + r'\b', text_lower)
            for w in aggregation_words
        )

        cleaned_text = text
        if has_aggregation:
            for agg_word in aggregation_words:
                cleaned_text = re.sub(
                    r'\b' + re.escape(agg_word) + r'\b', '',
                    cleaned_text, flags=re.IGNORECASE
                )
        cleaned_text = ' '.join(cleaned_text.split()).rstrip('?')

        if date_flag:
            chosen_dates = random.sample(INSTANT_SUGGESTIONS, min(3, len(INSTANT_SUGGESTIONS)))
            for date_phrase in chosen_dates:
                suggestions.append(f"{cleaned_text} {date_phrase}?")
        else:
            suggestions.append(f"{cleaned_text}?")

        return jsonify({
            "status": "failure",
            "reason": error_text,
            "suggestions": suggestions
        })

    if date_flag:
        base_text = text.strip().rstrip("?")
        chosen_dates = random.sample(DATE_SUGGESTIONS, min(3, len(DATE_SUGGESTIONS)))
        for date_phrase in chosen_dates:
            suggestions.append(f"{base_text} {date_phrase}")
        return jsonify({
            "status": "failure",
            "reason": error_text,
            "suggestions": suggestions
        })

    if intent == "process":
        base_text = text.strip().rstrip("?")
        for time_phrase in TIME_SUGGESTIONS:
            suggestions.append(f"{base_text} {time_phrase}")
        return jsonify({
            "status": "failure",
            "reason": error_text,
            "suggestions": suggestions
        })

    alias_data          = load_column_aliases(plant_id)
    analytic_alias_dict = alias_data.get("column_aliases_analytics", {})
    boolean_alias_dict  = alias_data.get("column_aliases_boolean", {})
    boolean_run_list    = alias_data.get("column_aliases_boolean_feedback", [])
    boolean_trip_list   = alias_data.get("column_aliases_boolean_trip", [])
    boolean_bypass_list = alias_data.get("column_aliases_boolean_bypass", [])

    def _extract_date_from_query(q):
        """Extract any date/time phrase present in the original query."""
        DATE_KEYWORDS = [
            r'\blast\s+\d+\s+days?\b',
            r'\blast\s+\d+\s+weeks?\b',
            r'\blast\s+\d+\s+months?\b',
            r'\blast\s+week\b',
            r'\blast\s+month\b',
            r'\bthis\s+week\b',
            r'\bthis\s+month\b',
            r'\byesterday\b',
            r'\btoday\b',
            r'\bnow\b',
            r'\blast\s+\d+\s+hours?\b',
            r'\bfrom\s+\w+\s+to\s+\w+\b',
            r'\bbetween\s+.+\s+and\s+.+\b',
        ]
        for pattern in DATE_KEYWORDS:
            m = re.search(pattern, q, re.IGNORECASE)
            if m:
                return m.group(0)
        return None

    def _extract_boolean_condition_from_query(q):
        """
        Detect a boolean state condition (run/trip/bypass and their aliases)
        present in the raw query text.
        Returns (canonical_type, matched_alias) or (None, None).
        """
        matches = []
        for canon, aliases in BOOLEAN_FEEDBACK_TYPES.items():
            for alias in aliases:
                if re.search(r'\b' + re.escape(alias) + r'\b', q, re.IGNORECASE):
                    matches.append((canon, alias))
        if not matches:
            return None, None
        matches.sort(key=lambda x: len(x[1]), reverse=True)
        return matches[0]

    def _col_label(col_name):
        """
        Return a readable label for a column.
        e.g. 'AIR_BLOWER_RUN_FB' → 'air blower'
        """
        readable = col_name.lower().replace("_", " ")
        for suffix in ("run fb", "trip fb", "bypass fb", " fb", " rt",
                       " run", " trip", " bypass"):
            if readable.endswith(suffix):
                readable = readable[: -len(suffix)].strip()
        return readable

    def _phrase_in_analytics(phrase):
        """
        Return True if `phrase` (e.g. 'air blower') appears in any analytics
        column name or analytics alias for this plant.
        Both the column key and every alias are checked as substrings.
        """
        phrase_lower = phrase.lower()
        for col, aliases in analytic_alias_dict.items():
            if phrase_lower in col.lower().replace("_", " "):
                return True
            for alias in aliases:
                if phrase_lower in alias.lower():
                    return True
        return False

    def _phrase_boolean_cols(phrase):
        """
        Return the list of boolean columns whose name or any alias contains
        `phrase` (e.g. 'air blower').
        """
        phrase_lower = phrase.lower()
        matched = []
        for col, aliases in boolean_alias_dict.items():
            if phrase_lower in col.lower().replace("_", " "):
                matched.append(col)
                continue
            for alias in aliases:
                if phrase_lower in alias.lower():
                    matched.append(col)
                    break
        return matched

    def _feedback_types_for_cols(cols):
        """
        Given a list of boolean column names, return which feedback
        types (run / trip / bypass) they belong to.

        A type is included only if:
        1. A BOOLEAN_FEEDBACK_TYPES keyword appears in the column name, AND
        2. The column is present in the corresponding plant-specific list
            (boolean_run_list / boolean_trip_list / boolean_bypass_list).

        This prevents suggesting e.g. bypass conditions for a plant that
        has no bypass-related columns configured.
        """
        type_to_list = {
            "run":    boolean_run_list,
            "trip":   boolean_trip_list,
            "bypass": boolean_bypass_list,
        }
        types_found = set()
        for col in cols:
            col_lower = col.lower().replace("_", " ")
            for fb_type, keywords in BOOLEAN_FEEDBACK_TYPES.items():
                for kw in keywords:
                    if re.search(r'\b' + re.escape(kw) + r'\b', col_lower):
                        if col in type_to_list[fb_type]:
                            types_found.add(fb_type)
                        break
        return types_found

    matched_key = None
    for key in WORD_PAIRS:
        if re.search(r'\b' + re.escape(key) + r'\b', text_lower):
            matched_key = key
            break

    if matched_key:
        values            = WORD_PAIRS[matched_key]
        date_phrase_in_query = _extract_date_from_query(text_lower)
        bool_canon, bool_alias = _extract_boolean_condition_from_query(text_lower)

        if re.match(r'\b(is|are)\b', text_lower):
            _prefix = "Is the"
        elif re.match(r'\b(was|were)\b', text_lower):
            _prefix = "Was the"
        else:
            _prefix = "What is the"

        seen         = set()
        chosen_dates = random.sample(DATE_SUGGESTIONS, min(len(DATE_SUGGESTIONS), 3))

        for val in values:
            combined_phrase = f"{matched_key} {val}"   # e.g. "air blower"

            in_analytics = _phrase_in_analytics(combined_phrase)
            bool_cols    = _phrase_boolean_cols(combined_phrase)
            in_boolean   = bool(bool_cols)

            date_str = date_phrase_in_query or (
                chosen_dates[len(seen) % len(chosen_dates)] if chosen_dates else ""
            )

            if in_analytics:
                parts = [_prefix, combined_phrase]
                if bool_alias:
                    parts.append(bool_alias)
                if date_str:
                    parts.append(date_str)
                candidate = " ".join(parts).rstrip() + "?"

                if candidate not in seen:
                    seen.add(candidate)
                    suggestions.append(candidate)

            elif in_boolean:
                fb_types = _feedback_types_for_cols(bool_cols)
                if not fb_types:
                        if boolean_run_list:
                            fb_types.add("run")
                        if boolean_trip_list:
                            fb_types.add("trip")
                        if boolean_bypass_list:
                            fb_types.add("bypass")

                if bool_alias:
                    candidate = f"{combined_phrase} {bool_alias} {date_str}".strip() + "?"
                    if candidate not in seen:
                        seen.add(candidate)
                        suggestions.append(candidate)
                else:
                    for fb_type in sorted(fb_types):

                        condition_aliases = BOOLEAN_FEEDBACK_TYPES.get(fb_type, [fb_type])

                        for cond_alias in condition_aliases[:2]:
                            candidate = f"{combined_phrase} {cond_alias} {date_str}?"

                            for cond_alias in condition_aliases[:2]:
                                date_str = random.choice(chosen_dates)

                                candidate = f"{combined_phrase} {cond_alias} {date_str}?"

                                if candidate not in seen:
                                    seen.add(candidate)
                                    suggestions.append(candidate)

                            if len(suggestions) >= 5:
                                break

                        if candidate not in seen:
                            seen.add(candidate)
                            suggestions.append(candidate)
                        if len(suggestions) >= 5:
                            break

            else:
                parts = [_prefix, combined_phrase]
                if bool_alias:
                    parts.append(bool_alias)
                if date_str:
                    parts.append(date_str)
                candidate = " ".join(parts).rstrip() + "?"

                if candidate not in seen:
                    seen.add(candidate)
                    suggestions.append(candidate)

            if len(suggestions) >= 5:
                break

        if len(suggestions) < 5 and values:
            extra_dates = [d for d in DATE_SUGGESTIONS if d != date_phrase_in_query]
            random.shuffle(extra_dates)

            for val in values:
                combined_phrase = f"{matched_key} {val}"
                in_analytics    = _phrase_in_analytics(combined_phrase)
                bool_cols       = _phrase_boolean_cols(combined_phrase)
                in_boolean      = bool(bool_cols)

                for d in extra_dates:
                    if in_boolean and not in_analytics:
                        fb_types  = _feedback_types_for_cols(bool_cols) or {"run"}
                        fb_type   = sorted(fb_types)[0]
                        cond_a    = BOOLEAN_FEEDBACK_TYPES.get(fb_type, [fb_type])[0]
                        used_cond = bool_alias if bool_alias else cond_a
                        candidate = f"{combined_phrase} {used_cond} {d}".strip() + "?"
                    else:
                        parts = [_prefix, combined_phrase]
                        if bool_alias:
                            parts.append(bool_alias)
                        parts.append(d)
                        candidate = " ".join(parts).rstrip() + "?"

                    if candidate not in seen:
                        seen.add(candidate)
                        suggestions.append(candidate)
                    if len(suggestions) >= 5:
                        break
                if len(suggestions) >= 5:
                    break

        random.shuffle(suggestions)
        suggestions = suggestions[:5]

        return jsonify({
            "status": "failure",
            "reason": error_text,
            "suggestions": suggestions
        })

    belongs_to_run = belongs_to_trip = belongs_to_bypass = belongs_to_analytics = False
    matched_boolean_cols  = []
    matched_analytic_cols = []

    for col_name, aliases in boolean_alias_dict.items():
        col_clean = col_name.lower().replace("_", " ")
        if text_lower in col_clean or any(text_lower in alias.lower() for alias in aliases):
            matched_boolean_cols.append(col_name)
            if col_name in boolean_run_list:    belongs_to_run = True
            if col_name in boolean_trip_list:   belongs_to_trip = True
            if col_name in boolean_bypass_list: belongs_to_bypass = True

    for col_name, aliases in analytic_alias_dict.items():
        col_clean = col_name.lower().replace("_", " ")
        if text_lower in col_clean or any(text_lower in alias.lower() for alias in aliases):
            matched_analytic_cols.append(col_name)
            belongs_to_analytics = True

    boolean_types_found = (
        (["run"] if belongs_to_run else []) +
        (["trip"] if belongs_to_trip else []) +
        (["bypass"] if belongs_to_bypass else [])
    )

    bool_canon_fb, bool_alias_fb = _extract_boolean_condition_from_query(text_lower)

    chosen_dates = random.sample(DATE_SUGGESTIONS, min(5, len(DATE_SUGGESTIONS)))

    if matched_boolean_cols:
        base_label = _col_label(matched_boolean_cols[0])
    elif matched_analytic_cols:
        base_label = _col_label(matched_analytic_cols[0])
    else:
        base_label = text_lower.strip().rstrip("?")

    if boolean_types_found and not belongs_to_analytics:
        if bool_alias_fb:
            for date_phrase in chosen_dates:
                suggestions.append(f"{base_label} {bool_alias_fb} {date_phrase}")
        else:
            for btype in set(boolean_types_found):
                condition_words = BOOLEAN_FEEDBACK_TYPES.get(btype, [])
                for condition_word in condition_words[:2]:
                    for date_phrase in chosen_dates:
                        suggestions.append(f"{base_label} {condition_word} {date_phrase}")

    elif belongs_to_analytics and not boolean_types_found:
        for date_phrase in chosen_dates:
            suggestions.append(f"What is the {base_label} {date_phrase}?")

    elif belongs_to_analytics and boolean_types_found:
        for date_phrase in chosen_dates:
            suggestions.append(f"What is the {base_label} {date_phrase}?")
        if bool_alias_fb:
            for date_phrase in chosen_dates:
                suggestions.append(f"{base_label} {bool_alias_fb} {date_phrase}")
        else:
            for btype in set(boolean_types_found):
                condition_words = BOOLEAN_FEEDBACK_TYPES.get(btype, [])
                for condition_word in condition_words[:2]:
                    for date_phrase in chosen_dates:
                        suggestions.append(f"{base_label} {condition_word} {date_phrase}")

    else:
        data = load_data()
        GENERIC_QUESTIONS = get_questions_by_plant_id(data, plant_id) or []
        suggestions = (
            random.sample(GENERIC_QUESTIONS, min(5, len(GENERIC_QUESTIONS)))
            if GENERIC_QUESTIONS else []
        )

    if suggestions:
        random.shuffle(suggestions)
        suggestions = suggestions[:5]

    return jsonify({
        "status": "failure",
        "reason": error_text,
        "suggestions": suggestions
    })

def get_error_message(field):
    """
     Return a user-friendly error message for a missing or invalid field.
    Parameters
    ----------
    field : str
        Name of the missing or invalid input field.
    Returns
    -------
    str
        Corresponding validation error message.
    """
    if field == "aggregation":
        return "Enter a valid aggregation parameter like avg, sum, min, max, count"
    elif field == "metric":
        return "Enter a valid metric parameter"
    elif field == "date_range":
        return "Enter a valid date_range parameter"
    else:
        return f"Missing field: {field}"

def combine_missing_fields(missing):
    """
    Convert a list of missing fields into user-friendly error messages.

    Parameters
    ----------
    missing : list[str]
        List of missing or invalid field names.

    Returns
    -------
    list[str] or None
        List of validation error messages, or None if no fields are missing.
    """

    if not missing:
        return None
    return [get_error_message(m) for m in missing]

def load_dataset(csv_path="processed_dataset.csv"):
    """
    Load a CSV dataset, normalize column names, and identify a date-like column.

    This function reads a CSV file into a pandas DataFrame, converts all column
    names to lowercase, and attempts to detect a date-related column
    (e.g., 'date', 'timestamp', or 'datetime'). The detected date column is
    parsed into pandas datetime format, and rows with invalid or missing
    datetime values are removed.

    Parameters
    ----------
    csv_path : str, optional
        Path to the CSV file to be loaded. Defaults to "processed_dataset.csv".

    Returns
    -------
    tuple (pd.DataFrame or None, str or None)
        - DataFrame with cleaned and parsed date column if successful
        - Name of the detected date column
        Returns (None, None) if loading fails or no date-like column is found.

    Notes
    -----
    If no valid date-like column is detected, or if the dataset cannot be
    loaded, an error message is printed and (None, None) is returned.
    """
    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.lower()
        date_col = None
        for col in df.columns:
            if col.lower() in ["date", "timestamp", "datetime"]:
                date_col = col
                break
        if date_col is None:
            print("ERROR: No date-like column found in CSV.")
            return None, None
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        return df, date_col
    except Exception as e:
        print("Dataset load error or Dataset is not yet prepared", e)
        return None, None

def filter_dataset_by_date(df, date_col, date_range):
    """
    Filter a dataset based on date range, day(s), and time window.
    """
    df = df.copy()
    flagged_reason = ""

    if date_range:
        try:
            from_raw = date_range["from"]
            to_raw = date_range["to"]
            day = date_range.get("day", [])
            time = date_range.get("time")            # safe .get() — key absent for multi-day "at"
            time_range = date_range.get("time_range") # new key: multi-day "at <time>" queries

            from_date_only = from_raw[:10] if len(from_raw) >= 10 else from_raw
            to_date_only = to_raw[:10] if len(to_raw) >= 10 else to_raw

            is_single_day = (from_date_only == to_date_only)

            is_multiday_at = (
                time_range is not None
                and isinstance(time_range, dict)
                and time_range.get("start") is not None
                and time_range.get("start") == time_range.get("end")
                and not is_single_day
            )

            is_point_query = (from_raw == to_raw) and not is_multiday_at

            if is_point_query:
                pinned_time_str = from_raw[11:] if len(from_raw) > 10 else None
                from_raw = f"{from_date_only} 00:00:00"
                to_raw   = f"{to_date_only} 23:59:59"

            elif time and isinstance(time, dict) and is_single_day:
                from_raw = f"{from_date_only} {time.get('start', '00:00:00')}"
                to_raw = f"{to_date_only} {time.get('end', '23:59:59')}"
            else:
                if len(from_raw) == 10:
                    from_raw += " 00:00:00"
                if len(to_raw) == 10:
                    to_raw += " 23:59:59"

            date_from = pd.to_datetime(from_raw)
            date_to = pd.to_datetime(to_raw)

            mask = (df[date_col] >= date_from) & (df[date_col] <= date_to)
            df = df.loc[mask].copy()

            if is_point_query and pinned_time_str:
                try:
                    at_time = pd.to_datetime(f"1970-01-01 {pinned_time_str}").time()
                    at_or_before = df[df[date_col].dt.time <= at_time]
                    if not at_or_before.empty:
                        df = at_or_before.loc[[at_or_before[date_col].idxmax()]]
                    else:
                        df = df.loc[[df[date_col].idxmin()]]
                except Exception as e:
                    print("Point-query nearest-past error:", e)

            elif is_multiday_at:
                at_time = pd.to_datetime(f"1970-01-01 {time_range['start']}").time()
                df["_date"] = df[date_col].dt.date
                rows = []
                for date_val, group in df.groupby("_date"):
                    at_or_before = group[group[date_col].dt.time <= at_time]
                    if not at_or_before.empty:
                        rows.append(at_or_before.loc[at_or_before[date_col].idxmax()])
                    else:
                        rows.append(group.loc[group[date_col].idxmin()])
                df = pd.DataFrame(rows).drop(columns=["_date"], errors="ignore").reset_index(drop=True)

        except Exception as e:
            print("Date-range filter error:", e)
            return None, "date is not in range"

    if day and len(day) > 0:
        df["day_name"] = df[date_col].dt.strftime("%A")

        df = df[df["day_name"].isin(day)]
        df = df.drop(columns=["day_name"], errors="ignore")

        if df.empty:
            return None, f"No data available for the specified day(s): {', '.join(day)}"

    if not is_multiday_at and not is_point_query and time and isinstance(time, dict) and time.get("start") and time.get("end"):
        from_date_only = date_range["from"][:10] if date_range.get("from") else None
        to_date_only = date_range["to"][:10] if date_range.get("to") else None

        if from_date_only and to_date_only and from_date_only != to_date_only:
            start_time = pd.to_datetime(time["start"]).time()
            end_time = pd.to_datetime(time["end"]).time()

            df = df[
                (df[date_col].dt.time >= start_time) &
                (df[date_col].dt.time <= end_time)
            ].copy()

    if df.empty:
        return None, "No data available for the given date range"

    return df, flagged_reason

def handle_boolean_question(result, database_location):

    """
    Handle boolean-type queries and return the latest condition status.

    Evaluates boolean metrics (e.g., running, tripped, bypassed) over a
    specified date range and returns whether the condition was observed,
    along with the most recent timestamp. Supports real-time evaluation
    when only a 'to' timestamp is provided.

    Parameters
    ----------
    result : dict
        Parsed query output containing resolved metrics, condition,
        condition text, and date range.
    database_location : str
        Path to the dataset file.

    Returns
    -------
    flask.Response
        JSON response containing boolean condition results per metric,
        or an error response if validation or data loading fails.
    """

    metric = result["metric_resolution"]["columns"] #result.get("metric", [])
    condition = result.get("condition")          # e.g. "running", "not running"
    date_range = result.get("date_range")
    condition_text = result.get("condition_text")

    df, date_col = load_dataset(database_location)
    if df is None:
        return _create_error_response(["Dataset not available"], 500)

    if not date_range["from"] and date_range["to"]:
        return _handle_realtime_request_boolean(date_range, metric, database_location,condition,condition_text)

    filtered_df, reason = filter_dataset_by_date(df, date_col, date_range)

    if filtered_df is None:
        return _create_error_response([reason], 400)

    agg_result = {}

    for m in metric:
        m=m.lower()
        if m not in filtered_df.columns:

            agg_result[m] = [{
                "name": condition,
                "value": None
            }]
            continue

        series = filtered_df[[date_col, m]].dropna()

        TRUE_VALUE = 1

        matched = series[series[m] == TRUE_VALUE]

        if matched.empty:
            value_text = f"{condition_text} not observed"
        else:
            last_ts = matched[date_col].max()
            value_text = f"{condition_text} active at {last_ts.strftime('%Y-%m-%d %H:%M:%S')}"

        if matched.empty:
            value_text = f"{condition_text} not observed"
        else:
            last_ts = matched[date_col].max()
            display = condition_text or condition
            value_text = f"{display} at {last_ts.strftime('%Y-%m-%d %H:%M:%S')}"

        agg_result[m] = [{
            "name": condition,
            "value": value_text
        }]

    return jsonify({
        "status": "success",
        "data": [
            {
                "line": [],
                "bar": [],
                "scatter": [],
                "histogram": [],
                "heatmap": []
            }
        ],
        "result": agg_result,
        "compare_status": False
    })

def aggregate_daily(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """
    Aggregate a DataFrame to daily-level averages.

    Args:
        df (pd.DataFrame): Input DataFrame containing time-series data
        date_col (str): Name of the column containing date/time values

    Returns:
        pd.DataFrame: A DataFrame aggregated at daily granularity with
                      mean values for each day
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col)
    return df.resample("D", on=date_col).mean().reset_index()

def aggregate_dynamic(df: pd.DataFrame, date_col: str) -> Tuple[pd.DataFrame, str]:
    """
    Dynamically aggregate time-series data based on the data time span.
        - ≤ 7 days   → Hourly aggregation
        - ≤ 60 days  → Daily aggregation
        - > 60 days  → Weekly aggregation (week starting on Monday)
    Args:
        df (pd.DataFrame): Input DataFrame containing time-series data
        date_col (str): Name of the column containing date/time values

    Returns:
        Tuple[pd.DataFrame, str]:
            - Aggregated DataFrame
            - Aggregation level used ("hourly", "daily", or "weekly")
    """
    df = df.copy()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col)

    num_days = df[date_col].dt.floor("D").nunique()

    if num_days <= 7:
        df_agg = (
            df
            .resample("h", on=date_col)
            .mean()
            .reset_index()
        )
        return df_agg, "hourly"

    elif num_days <= 60:
        df_agg = (
            df
            .resample("D", on=date_col)
            .mean()
            .reset_index()
        )
        return df_agg, "daily"

    else:
        df_agg = (
            df
            .resample("W-MON", on=date_col)
            .mean()
            .reset_index()
        )
        return df_agg, "weekly"

def clean_for_plot(df, date_col, metric_col):

    """
    Clean and prepare data for plotting.

    Removes rows with missing timestamps or metric values and
    sorts the data by the datetime column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    date_col : str
        Name of the datetime column.
    metric_col : str
        Name of the metric column.

    Returns
    -------
    pd.DataFrame
        Cleaned and time-sorted DataFrame ready for plotting.
    """
    df = df.copy()
    df = df.dropna(subset=[date_col])
    df = df.dropna(subset=[metric_col])
    df = df.sort_values(date_col)
    return df

FIXED_COLOR_RULES = {
    "total flow treated water fm1 (totalizer) m3": "blue",
    "total flow treated water fm2 (totalizer) m3": "blue"
}

def normalize_metric_key(metric):
    return metric.lower().strip()

def assign_colors(metrics):
    COLOR_PALETTE = [
        "red", "green", "orange", "purple",
        "brown", "pink", "gray", "olive", "cyan"
    ]

    color_map = {}
    used_colors = set()

    for metric in metrics:
        key = normalize_metric_key(metric)
        if key in FIXED_COLOR_RULES:
            color = FIXED_COLOR_RULES[key]
            color_map[metric] = color
            used_colors.add(color)

    palette_idx = 0
    for metric in metrics:
        if metric in color_map:
            continue

        while COLOR_PALETTE[palette_idx % len(COLOR_PALETTE)] in used_colors:
            palette_idx += 1

        color = COLOR_PALETTE[palette_idx % len(COLOR_PALETTE)]
        color_map[metric] = color
        used_colors.add(color)
        palette_idx += 1

    return color_map

def generate_multi_line_json(df, metric_cols, date_col, output_file="line.json"):
    """
    Produces a combined line chart JSON containing one series per metric in metric_cols.
    df must contain date_col + all metric_cols.
    """
    color_map = assign_colors(metric_cols)
    series_list = []
    freq = "daily"
    base_x = None
    combined_traces = []
    for idx, met in enumerate(metric_cols):
        tmp = df[[date_col, met]].copy()
        try:
            tmp_agg, freq = aggregate_dynamic(tmp, date_col)
            tmp_agg = clean_for_plot(tmp_agg, date_col, met)
            if tmp_agg.empty:
                y = []
                x_labels = []
            else:
                x_labels = format_x_axis(tmp_agg[date_col], freq)
                y = tmp_agg[met].fillna(np.nan).tolist()
            if base_x is None:
                base_x = x_labels
            combined_traces.append({
                "x": x_labels,
                "y": y,
                "type": "line",
                "mode": "lines",
                "name": met,
                "freq": freq,
                "color": color_map.get(met)
            })
        except Exception as e:
            combined_traces.append({
                "x": [],
                "y": [],
                "type": "line",
                "mode": "lines",
                "name": met,
                "freq": freq
            })

    line_json = {"line": combined_traces}
    return line_json

def generate_multi_bar_json(df, metric_cols, date_col, output_file="bar.json"):
    """
    Produces a grouped bar chart JSON: one trace per metric (similar to multi-line).
    """
    color_map = assign_colors(metric_cols)
    combined_traces = []
    freq = "daily"
    for met in metric_cols:
        tmp = df[[date_col, met]].copy()
        try:
            tmp_agg, freq = aggregate_dynamic(tmp, date_col)
            tmp_agg = clean_for_plot(tmp_agg, date_col, met)
            x_labels = format_x_axis(tmp_agg[date_col], freq)
            y = tmp_agg[met].fillna(np.nan).tolist()
            combined_traces.append({
                "x": x_labels,
                "y": y,
                "type": "bar",
                "name": met,
                "freq": freq,
                "color": color_map.get(met)
            })
        except Exception:
            combined_traces.append({
                "x": [],
                "y": [],
                "type": "bar",
                "name": met,
                "freq": freq
            })
    bar_json = {"bar": combined_traces}
    return bar_json

def generate_histogram_json_for_metric(df, metric_col, output_file="histogram.json"):
    """
    Histogram for a single metric (df can be single-column or larger).
    """
    series = df[metric_col].dropna()
    if series.empty:
        return {"histogram": []}
    counts, bins = np.histogram(series.values, bins="auto")
    centers = (bins[:-1] + bins[1:]) / 2
    hist_json = {
        "histogram": [{
            "x": centers.tolist(),
            "y": counts.tolist(),
            "type": "histogram",
            "name": metric_col
        }]
    }
    return hist_json

def generate_scatter_json_updated(df, metric_cols, date_col, output_file="scatter.json"):
    """
    Scatter behaves similar to line chart BUT with restrictions:
      - Allowed metrics: 1 or 2 only
      - ALWAYS date vs metric (NOT metric vs metric)
      - Same dynamic resampling + cleaning as line chart
      - 1 trace per metric (max 2 traces)
    """
    color_map = assign_colors(metric_cols)
    if len(metric_cols) == 0 or len(metric_cols) > 2:
        print("[SCATTER SKIPPED] Scatter supports only 1 or 2 metric columns.")
        return {"scatter": []}

    scatter_traces = []
    freq = "daily"

    for met in metric_cols:
        try:
            tmp = df[[date_col, met]].copy()

            tmp_agg, freq = aggregate_dynamic(tmp, date_col)

            tmp_agg = clean_for_plot(tmp_agg, date_col, met)

            if tmp_agg.empty:
                scatter_traces.append({
                    "x": [],
                    "y": [],
                    "type": "scatter",
                    "mode": "markers",
                    "name": met,
                    "freq": freq
                })
                continue

            x_labels = format_x_axis(tmp_agg[date_col], freq)
            y_vals = tmp_agg[met].fillna(np.nan).tolist()

            scatter_traces.append({
                "x": x_labels,
                "y": y_vals,
                "type": "scatter",
                "mode": "markers",
                "name": met,
                "freq": freq,
                "color": color_map.get(met)
            })

        except Exception as e:
            print(f"Scatter failed for metric {met}: {e}")
            scatter_traces.append({
                "x": [],
                "y": [],
                "type": "scatter",
                "mode": "markers",
                "name": met,
                "freq": freq
            })

    scatter_json = {"scatter": scatter_traces}

    return scatter_json

def detect_date_column(df: pd.DataFrame) -> Optional[str]:
    """
    Detect the most likely datetime column in a DataFrame.

    Checks for an existing datetime-typed column first, then looks for
    common date-related column names, and finally attempts datetime
    parsing on remaining columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    str or None
        Name of the detected datetime column, or None if no suitable
        column is found.
    """
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    candidates = ["date", "timestamp", "datetime", "time"]
    for col in df.columns:
        if any(k in col.lower() for k in candidates):
            try:
                pd.to_datetime(df[col], errors="raise")
                return col
            except:
                pass
    for col in df.columns:
        try:
            pd.to_datetime(df[col], errors="raise")
            return col
        except:
            pass
    return None

def generate_heatmap_json(df, date_col, output_file="heatmap.json"):
    if not date_col:
        raise ValueError("No timestamp/date column found.")
    numeric_cols = [c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) not in (2, 3):
        raise ValueError(
            f"Heatmap requires exactly 2 or 3 numeric columns. Found {len(numeric_cols)}: {numeric_cols}"
        )
    df_daily = aggregate_daily(df, date_col)
    df_daily = df_daily.dropna(subset=numeric_cols)

    x_labels = df_daily[date_col].astype(str).tolist()
    z_matrix = [df_daily[c].tolist() for c in numeric_cols]
    heatmap_json = {
        "heatmap_chart": [{
            "x": x_labels,
            "y": numeric_cols,
            "z": z_matrix,
            "type": "heatmap",
            "colorscale": "Viridis"
        }]
    }
    return heatmap_json

def compute_aggregation_result(df, metric_col, date_col, aggregation_name, date_range=None):
    """
    Compute aggregation with properly formatted date range
    """
    series = df[metric_col].dropna()
    agg = aggregation_name.lower()
    value = None
    try:
        if agg in ("average", "avg", "mean"):
            value = float(series.mean()) if not series.empty else None
        elif agg == "maximum":
            value = float(series.max()) if not series.empty else None
        elif agg == "minimum":
            value = float(series.min()) if not series.empty else None
        elif agg == "sum":
            value = float(series.sum()) if not series.empty else None
        elif agg == "difference":
            value = None
            try:
                if date_range is None or "from" not in date_range or "to" not in date_range:
                    value = None
                else:
                    start_date = pd.to_datetime(date_range["from"], errors='coerce').date()
                    end_date = pd.to_datetime(date_range["to"], errors='coerce').date()

                    df2 = df[[date_col, metric_col]].dropna()
                    df2[date_col] = pd.to_datetime(df2[date_col], errors='coerce')
                    df2 = df2.dropna(subset=[date_col])

                    start_sum = df2[df2[date_col].dt.date == start_date][metric_col].sum()

                    end_sum = df2[df2[date_col].dt.date == end_date][metric_col].sum()

                    value = float(abs(end_sum - start_sum))

            except Exception as e:
                print("Difference aggregation error:", e)
                value = None
            flag=0

    except Exception as e:
        print("Aggregation compute error:", e)
        value = None

    from_val = date_range.get("from") if date_range else None
    to_val = date_range.get("to") if date_range else None
    time_val = date_range.get("time") if date_range else None

    from_date = from_val[:10] if from_val and len(from_val) >= 10 else from_val
    to_date = to_val[:10] if to_val and len(to_val) >= 10 else to_val
    is_single_day = (from_date == to_date) if (from_date and to_date) else False

    result = {
        "name": aggregation_name,
        "value": value,
        "date_range": {
            "from": from_val,
            "to": to_val
        }
    }

    if time_val and isinstance(time_val, dict) and not is_single_day:
        if time_val.get("start") and time_val.get("end"):
            result["date_range"]["time_range"] = {
                "start": time_val["start"],
                "end": time_val["end"]
            }

    return result

def _create_error_response(reason, status_code):
    """
    Build a standardized error response.

    Parameters
    ----------
    reason : str or list[str]
        Error message(s) describing the failure.
    status_code : int
        HTTP status code to return.

    Returns
    -------
    tuple
        (flask.Response, int) containing the error response and status code.
    """
    if isinstance(reason, str):
        reason = [reason]

    return jsonify({
        "status": "failure",
        "reason": reason
    }), status_code

def _create_success_response(charts_data, agg_result,download_token,compare_status=False):

    """
    Build a standardized success response payload.

    Parameters
    ----------
    charts_data : dict
        Dictionary containing chart data by type.
    agg_result : dict
        Aggregation or computation results.
    download_token : str
        Token used for dataset download (may be empty).

    Returns
    -------
    flask.Response
        JSON response with charts, results, and download token.
    """

    chart_payload = {
        "line": charts_data.get("line", []),
        "histogram": charts_data.get("histogram", []),
        "bar": charts_data.get("bar", []),
        "scatter": charts_data.get("scatter", []),
        "heatmap": charts_data.get("heatmap_chart", [])
    }

    normalized_chart_payload = _normalize_response_payload(chart_payload)
    normalized_agg_result = _normalize_response_payload(agg_result)

    return jsonify({
        "status": "success",
        "data": [normalized_chart_payload],
        "result": normalized_agg_result,
        "download_token": download_token,
        "compare_status": compare_status
    })

def _validate_input_parameters(aggregation, metric, date_range):
    """
    Validate required input parameters for a query.

    Checks for missing or incomplete metric and date range information
    needed to process the request.

    Parameters
    ----------
    aggregation : list or None
        Aggregation types requested (optional).
    metric : list or None
        Metrics requested by the user.
    date_range : dict or None
        Date range information with keys "from" and "to".

    Returns
    -------
    list
        List of missing fields or validation error messages.
    """

    missing = []

    if not metric:
        missing.append("metric")

    if not date_range or (not date_range.get("to") and not date_range.get("from")):
        missing.append("date_range")

    return missing

def format_x_axis(dt_series: pd.Series, freq: str):
    """
    Format datetime values for chart x-axis labels.

    Parameters
    ----------
    dt_series : pd.Series
        Series containing datetime values.
    freq : str
        Aggregation frequency (e.g., "hourly", "daily", "weekly").

    Returns
    -------
    list[str]
        Formatted datetime values as strings for x-axis labels.
    """
    if freq == "hourly":
        return dt_series.astype(str).tolist()
    elif freq == "daily":
        return dt_series.astype(str).tolist()
    elif freq == "weekly":
        return dt_series.astype(str).tolist()
    else:
        return dt_series.astype(str).tolist()

def _is_realtime_mode(date_range):
    """
    Determine whether the request is in real-time mode.

    Real-time mode is detected when a 'to' timestamp is provided
    without a corresponding 'from' value. The 'to' timestamp
    is also validated for datetime format.

    Parameters
    ----------
    date_range : dict or None
        Date range dictionary with optional keys "from" and "to".

    Returns
    -------
    tuple (bool, str or None)
        - True if real-time mode is detected, otherwise False
        - Error message if the 'to' timestamp is invalid, otherwise None
    """
    if date_range and (not date_range.get("from")) and date_range.get("to"):
        try:
            pd.to_datetime(date_range["to"])
            return True, None
        except:
            return True, "Invalid date format"
    return False, None

def _handle_realtime_request_boolean(date_range, metric, database_location,condition,condition_text):
    """
    Handles real-time boolean feedback queries (run / trip / bypass).

    Logic:
    - Fetch latest row <= requested time
    - For each boolean feedback column:
        1 → feedback active
        0 → feedback not active
    """

    current_time = pd.to_datetime(date_range["to"], errors="coerce")
    if pd.isna(current_time):
        return _create_error_response(
            ["Invalid datetime format for realtime request"],
            400
        )

    df, date_col = load_dataset(csv_path=database_location)
    if df is None:
        return _create_error_response(
            ["Dataset loading failed"],
            500
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    latest_rows = (
        df[df[date_col] <= current_time]
        .sort_values(date_col)
        .tail(1)
    )

    if latest_rows.empty:
        return _create_error_response(
            ["No data available at the requested time"],
            400
        )

    realtime_output = {}

    for m in metric:
        m = m.lower()

        if m not in latest_rows.columns:
            realtime_output[m] = {
                "name": condition_text,
                "value": None
            }
            continue

        value = latest_rows[m].iloc[0]
        ts = latest_rows[date_col].iloc[0]

        if hasattr(ts, "strftime"):
            ts = ts.strftime("%Y-%m-%d %H:%M:%S")

        state_mappings = {
            'run': ('run', 'not run'),
            'running': ('running', 'not running'),
            'trip': ('trip', 'not trip'),
            'tripped': ('tripped', 'not tripped'),
            'bypass': ('bypass', 'not bypass'),
            'bypassed': ('bypassed', 'not bypassed'),
            'start': ('start', 'not start'),
            'started': ('started', 'not started'),
            'stop': ('stop', 'not stop'),
            'stopped': ('stopped', 'not stopped'),
            'active': ('active', 'not active'),
            'on': ('on', 'not on'),
            'enabled': ('enabled', 'not enabled'),
            'open': ('open', 'not open'),
            'closed': ('closed', 'not closed'),
            'alarm': ('in alarm', 'not in alarm'),
            'fault': ('in fault', 'not in fault'),
            'healthy': ('healthy', 'not healthy')
        }

        condition_lower = condition_text.lower()
        final_value = condition_text
        found = False

        for keyword, (positive_form, negative_form) in state_mappings.items():
            if keyword in condition_lower:
                idx = condition_lower.find(keyword)

                replacement = positive_form if value == 1 else negative_form

                final_value = condition_text[:idx] + replacement + condition_text[idx+len(keyword):]
                found = True
                break

        if not found:
            if value == 1:
                final_value = condition_text
            else:
                final_value = f"not {condition_text}"

        realtime_output[m] = {
            "name": condition_text,
            "value": f"{final_value} at {ts}"
        }

    return _create_success_response(
        charts_data={},
        agg_result=realtime_output,
        download_token=""
    )

def _handle_realtime_request(date_range, metric,database_location):

    """
    Fetch and return the latest available metric values up to a given timestamp.

    Parameters
    ----------
    date_range : dict
        Date range containing a required "to" timestamp.
    metric : list[str]
        List of metric names to retrieve.
    database_location : str
        Path to the dataset file.

    Returns
    -------
    flask.Response
        Success response containing the latest metric values and timestamps,
        or an error response if data is unavailable or invalid.
    """

    current_time = pd.to_datetime(date_range["to"])
    df, date_col = load_dataset(csv_path=database_location)

    if df is None:
        return _create_error_response(["Dataset loading failed"], 500)

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    latest_rows = df[df[date_col] <= current_time].sort_values(date_col).tail(1)

    if latest_rows.empty:
        return _create_error_response(["No data available at the requested time"], 400)

    realtime_output = {}
    latest_rows.columns = latest_rows.columns.str.lower()
    for m in metric:
        if m in latest_rows.columns:
            date_val = latest_rows["date"].iloc[0]

            if hasattr(date_val, "strftime"):
                date_val = date_val.strftime("%Y-%m-%d %H:%M:%S")
            realtime_output[m] = {
                "value": latest_rows[m].iloc[0].item(),
                "date": date_val
            }
        else:
            realtime_output[m] = {
                "value": None,
                "date": None
            }

    return _create_success_response({},realtime_output,download_token="")

def _generate_chart(generator_func, subset_df, *args, default_key):
    """Generic wrapper for chart generation and exception handling."""
    """
    Safely generate chart data using a chart generator function.
    Wraps chart generation with exception handling and extracts
    the expected chart list from the result.

    Parameters
    ----------
    generator_func : callable
        Chart generation function.
    subset_df : pd.DataFrame
        Input DataFrame for chart generation.
    *args
        Additional arguments passed to the generator function.
    default_key : str
        Key used to extract chart data from the generator output.

    Returns
    -------
    tuple
        (
            list of chart data,
            str error message or None
        )
    """
    chart_json = {default_key: []}
    error = None
    try:
        chart_json = generator_func(subset_df, *args)
    except Exception as e:
        error = f"{default_key} chart skipped: {e}"

    return chart_json.get(default_key, []), error

def _generate_all_charts(subset_df, metric, date_col):
    """
    Generate all supported chart types for the given metrics.

    Creates line, histogram, bar, scatter, and heatmap charts.
    Chart generation failures are captured and returned as warnings
    without interrupting the overall response.

    Parameters
    ----------
    subset_df : pd.DataFrame
        Filtered dataset used for chart generation.
    metric : list[str]
        List of metric columns.
    date_col : str
        Name of the datetime column.

    Returns
    -------
    tuple
        (
            dict containing chart data by type,
            list of chart generation warnings
        )
    """

    charts = {}
    chart_errors = []

    def generate_histogram_list(df, metrics):
        hist_list = []
        for m in metrics:
            try:
                hist = generate_histogram_json_for_metric(df, m)
                hist_list.extend(hist.get("histogram", []))
            except Exception as e:
                chart_errors.append(f"Histogram skipped for {m}: {e}")
        return {"histogram": hist_list}

    chart_config = [
        ("line", generate_multi_line_json, [metric, date_col], "line"),
        ("histogram", generate_histogram_list, [metric], "histogram"),
        ("bar", generate_multi_bar_json, [metric, date_col], "bar"),
        ("scatter", generate_scatter_json_updated, [metric, date_col], "scatter"),
        ("heatmap_chart", generate_heatmap_json, [date_col], "heatmap_chart"),
    ]

    for key, func, args, default_key in chart_config:
        if key == "histogram":
            charts[key], error = _generate_chart(func, subset_df, *args, default_key=default_key)
        else:
            chart_data_list, error = _generate_chart(func, subset_df, *args, default_key=default_key)
            charts[key] = chart_data_list

        if error:
            chart_errors.append(error)

    return charts, chart_errors

def compute_count_and_list_days(value_df, metric, date_col, threshold):
    """
    Compute count and list of unique days where cumulative metric meets threshold.

    NOTE: df is already filtered by date range before this function is called.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing time-series data (already filtered by date range).
    metric : str
        Name of the cumulative metric column.
    date_col : str
        Name of the datetime column.
    threshold : dict
        Threshold condition with operator and value(s).

    Returns
    -------
    dict
        {
            "count": int (number of unique days),
            "dates": List[str],
            "day_names": List[str],
            "details": List[dict]
        }
    """

    result_status = bool(threshold and threshold.get("operator"))

    if result_status:
        operator = threshold.get("operator")
        result_status = True
    elif not result_status:
        operator = None
        return {}, result_status

    value_df["day_name"] = value_df["date"].apply(lambda x: x.strftime("%A"))

    if operator == 'between':
        min_val = threshold.get("min_value")
        max_val = threshold.get("max_value")
        filtered = value_df[
            (value_df[metric] >= min_val) &
            (value_df[metric] <= max_val)
        ]
    elif operator == '>':
        filtered = value_df[value_df[metric] > threshold.get("value")]
    elif operator == '>=':
        filtered = value_df[value_df[metric] >= threshold.get("value")]
    elif operator == '<':
        filtered = value_df[value_df[metric] < threshold.get("value")]
    elif operator == '<=':
        filtered = value_df[value_df[metric] <= threshold.get("value")]
    elif operator == '==':
        filtered = value_df[value_df[metric] == threshold.get("value")]
    else:
        filtered = value_df

    details = []
    for _, row in filtered.iterrows():
        details.append({
            "date": row['date'].strftime("%Y-%m-%d"),
            "day_name": row['day_name'],
            "value": round(float(row[metric]), 2)
        })

    count = len(filtered)

    return {
        "name": "count",
        "value": count,
        "days": [d["day_name"] for d in details],
        "details": details,
    }, result_status

AGG_SYNONYMS = {
    "average": ["average", "avg", "mean"],
    "sum": ["sum", "total"],
    "count": ["count", "number of", "how many"],
    "maximum": ["max", "maximum", "highest"],
    "minimum": ["min", "minimum", "lowest"],
}

def get_aggregation_type(aggregation):
    """
    Determine the aggregation type from the aggregation parameter.

    Parameters
    ----------
    aggregation : str or None
        The aggregation operation requested.

    Returns
    -------
    str or None
        The standardized aggregation type (e.g., 'average', 'sum', 'count')
        or None if no aggregation is specified.
    """
    if aggregation is None:
        return None

    aggregation_lower = str(aggregation).lower()

    for agg_type, synonyms in AGG_SYNONYMS.items():
        if any(syn in aggregation_lower for syn in synonyms):
            return agg_type

    return None

def _compute_all_aggregations(subset_df, metric, aggregation, date_col, date_range):
    """
    Compute aggregation results with proper time handling
    """
    agg_result = {}

    formatted_date_range = _format_date_range_output(date_range)

    for m in metric:
        agg_result[m] = []

        if aggregation is None or len(aggregation) == 0:
            without_agg = {"date_range": formatted_date_range}
            agg_result[m].append(without_agg)
        else:
            for agg_name in aggregation:
                try:
                    result = compute_aggregation_result(subset_df, m, date_col, agg_name, date_range)
                    result["date_range"] = formatted_date_range
                    agg_result[m].append(result)
                except Exception as e:
                    print(f"Aggregation failed for {m} with {agg_name}: {e}")
                    agg_result[m].append({
                        "name": agg_name,
                        "value": None,
                        "date_range": formatted_date_range
                    })

    return agg_result

import re

METRIC_RATIO_CONFIG = {
    "total power consumption kw": {
        "denominator_pattern": r"total flow treated water fm\d+ \(totalizer\) m3",
        "unit": "kWh/m3",
        "trigger_keywords": ["specific"]
    }
}

AGG_SYNONYMS = {
    "average": ["average", "avg", "mean"],
    "sum": ["sum", "total"],
    "count": ["count", "number of", "how many"],
    "maximum": ["max", "maximum", "highest"],
    "minimum": ["min", "minimum", "lowest"],
}

def get_aggregation_type(aggregation):
    """
    Determine the aggregation type from the aggregation parameter.

    Parameters
    ----------
    aggregation : str or None
        The aggregation operation requested.

    Returns
    -------
    str or None
        The standardized aggregation type (e.g., 'average', 'sum', 'count') or None if no aggregation is specified.
    """
    if aggregation is None:
        return None
    aggregation_lower = str(aggregation).lower()
    for agg_type, synonyms in AGG_SYNONYMS.items():
        if any(syn in aggregation_lower for syn in synonyms):
            return agg_type
    return None

def query_asks_for_specific(text):
    """
    Check if the query asks for "specific" consumption/power/energy.

    Parameters
    ----------
    text : str
        The query text

    Returns
    -------
    bool
        True if query mentions "specific" with power-related terms
    """
    text_lower = text.lower()

    specific_patterns = [
        r'specific\s+(?:\w+\s+){0,3}power',
        r'specific\s+(?:\w+\s+){0,3}consumption',
        r'specific\s+(?:\w+\s+){0,3}energy',
        r'specific\s+(?:\w+\s+){0,3}electricity'
    ]

    return any(re.search(pattern, text_lower) for pattern in specific_patterns)

def find_denominator_metric(subset_df, numerator_metric):
    """
    Find the appropriate denominator metric from the dataframe based on configuration.
    The denominator will have the same suffix (_cumm or not) as the numerator.

    Parameters
    ----------
    subset_df : pd.DataFrame
        The dataframe containing all metrics
    numerator_metric : str
        The numerator metric (e.g., 'total power consumption kw_cumm')

    Returns
    -------
    tuple
        (denominator_metric_name, unit) or (None, None) if not found
    """
    base_metric = numerator_metric.replace("_cumm", "")

    if base_metric not in METRIC_RATIO_CONFIG:
        return None, None

    config = METRIC_RATIO_CONFIG[base_metric]

    denominator_pattern = config["denominator_pattern"]
    unit = config.get("unit", "")

    pattern = re.compile(denominator_pattern, re.IGNORECASE)

    has_cumm_suffix = numerator_metric.endswith("_cumm")

    for col in subset_df.columns:
        col_base = col.replace("_cumm", "")

        if pattern.match(col_base):
            if has_cumm_suffix:
                if col.endswith("_cumm"):
                    return col, unit
                else:
                    return col + "_cumm", unit
            else:
                if col.endswith("_cumm"):
                    return col.replace("_cumm", ""), unit
                else:
                    return col, unit  # Already doesn't have _cumm

    print(f"Warning: No denominator metric found matching pattern '{denominator_pattern}'")
    return None, None

def compute_daily_cumulative(df, metric, date_col, aggregation, denominator_metric=None):
    """
    Compute daily cumulative values for a metric.
    For the first day, the value is calculated as (last - first).
    For subsequent days, the value is calculated as (last value of current day - last value of previous day).

    If denominator_metric is provided, computes the ratio of metric/denominator_metric for each day.
    If aggregation is specified, performs that operation on the daily values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing time-series data.
    metric : str
        Name of the metric column to compute cumulative values for.
    date_col : str
        Name of the datetime column.
    aggregation : str or None
        The aggregation operation to perform on daily values.
    denominator_metric : str or None
        Optional denominator metric to compute ratio (metric / denominator_metric)

    Returns
    -------
    tuple
        ( pd.DataFrame with columns ["date", metric] containing daily cumulative values,
          float or None representing the aggregated value across the entire period )
    """
    if denominator_metric is not None:
        df_calc = df[[date_col, metric, denominator_metric]].dropna().copy()
        df_calc = df_calc.sort_values(date_col)

        df_calc["_date_only"] = df_calc[date_col].dt.date

        daily_numerator = (
            df_calc.groupby("_date_only")
            .agg({
                metric: ['first', 'last'],
                date_col: 'first'
            })
            .reset_index()
        )

        daily_numerator.columns = ['_date_only', 'num_first', 'num_last', 'date']

        daily_denominator = (
            df_calc.groupby("_date_only")[denominator_metric]
            .agg(first="first", last="last")
            .reset_index()
        )
        daily_denominator.columns = ['_date_only', 'den_first', 'den_last']

        daily = daily_numerator.merge(daily_denominator, on="_date_only")

        numerator_values = []
        for i, row in daily.iterrows():
            if i == 0:
                value = row["num_last"] - row["num_first"]
            else:
                value = row["num_last"] - daily.loc[i - 1, "num_last"]
            numerator_values.append(value)

        denominator_values = []
        for i, row in daily.iterrows():
            if i == 0:
                value = row["den_last"] - row["den_first"]
            else:
                value = row["den_last"] - daily.loc[i - 1, "den_last"]
            denominator_values.append(value)

        daily[metric] = [n / (d if d != 0 else 1) for n, d in zip(numerator_values, denominator_values)]

        agg_type = get_aggregation_type(aggregation)

        if agg_type is None:
            total_numerator = daily["num_last"].iloc[-1] - daily["num_last"].iloc[0]
            total_denominator = daily["den_last"].iloc[-1] - daily["den_last"].iloc[0]
            overall_value = total_numerator / (total_denominator if total_denominator != 0 else 1)
        else:
            ratio_values = daily[metric].dropna()

            if agg_type == "average":
                overall_value = ratio_values.mean()
            elif agg_type == "sum":
                total_numerator = daily["num_last"].iloc[-1] - daily["num_last"].iloc[0]
                total_denominator = daily["den_last"].iloc[-1] - daily["den_last"].iloc[0]
                overall_value = total_numerator / (total_denominator if total_denominator != 0 else 1)
            elif agg_type == "count":
                overall_value = ratio_values.count()
            elif agg_type == "maximum":
                overall_value = ratio_values.max()
            elif agg_type == "minimum":
                overall_value = ratio_values.min()
            else:
                overall_value = ""

        return daily[["date", metric]], overall_value

    df = df[[date_col, metric]].dropna().copy()
    df = df.sort_values(date_col)

    df["_date_only"] = df[date_col].dt.date

    daily = (
        df.groupby("_date_only")
        .agg({
            metric: ['first', 'last'],
            date_col: 'first'
        })
        .reset_index()
    )
    daily.columns = ['_date_only', 'first', 'last', 'date']

    values = []
    for i, row in daily.iterrows():
        if i == 0:
            value = row["last"] - row["first"]
        else:
            value = row["last"] - daily.loc[i - 1, "last"]
        values.append(value)

    daily[metric] = values

    agg_type = get_aggregation_type(aggregation)

    if agg_type is None:
        overall_value = daily["last"].iloc[-1] - daily["last"].iloc[0]
    else:
        daily_values_excluding_first = daily[metric].iloc[1:]

        if agg_type == "average":
            overall_value = daily_values_excluding_first.mean()
        elif agg_type == "sum":
            overall_value = daily["last"].iloc[-1] - daily["last"].iloc[0]
        elif agg_type == "count":
            overall_value = daily_values_excluding_first.count()
        elif agg_type == "maximum":
            overall_value = daily_values_excluding_first.max()
        elif agg_type == "minimum":
            overall_value = daily_values_excluding_first.min()
        else:
            overall_value = ""

    return daily[["date", metric]], overall_value

def compute_today_cumulative(df, metric, denominator_metric=None):
    """
    Computes the cumulative change for a metric over the current day.
    If denominator_metric is provided, computes the ratio.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing time-ordered data for the day.
    metric : str
        Column name of the metric to compute the cumulative value for.
    denominator_metric : str or None
        Optional denominator metric to compute ratio

    Returns
    -------
    float or None
        Difference between the last and first non-null values of the metric.
        If denominator_metric is provided, returns the ratio.
        Returns None if insufficient data is available.
    """
    if denominator_metric is not None:
        numerator_series = df[metric].dropna()
        denominator_series = df[denominator_metric].dropna()

        if len(numerator_series) < 2 or len(denominator_series) < 2:
            return None

        numerator_cumulative = numerator_series.iloc[-1] - numerator_series.iloc[0]
        denominator_cumulative = denominator_series.iloc[-1] - denominator_series.iloc[0]

        if denominator_cumulative == 0:
            denominator_cumulative = 1

        return numerator_cumulative / denominator_cumulative

    series = df[metric].dropna()
    if len(series) < 2:
        return None
    return series.iloc[-1] - series.iloc[0]

def query_asks_for_both_regular_and_specific(text):
    """
    Check if query asks for BOTH regular power/consumption AND specific version.

    Examples:
    - "power consumption and specific consumption" → True
    - "total power and specific power" → True
    - "specific power consumption" → False (only specific)
    - "power consumption" → False (only regular)

    Parameters
    ----------
    text : str
        The query text

    Returns
    -------
    bool
        True if query asks for both regular and specific
    """
    text_lower = text.lower()

    specific_patterns = [
        r'specific\s+(?:\w+\s+){0,3}power',
        r'specific\s+(?:\w+\s+){0,3}consumption',
        r'specific\s+(?:\w+\s+){0,3}energy',
        r'specific\s+(?:\w+\s+){0,3}electricity'
    ]

    has_specific = any(re.search(pattern, text_lower) for pattern in specific_patterns)

    if not has_specific:
        return False

    power_keywords = ['power consumption', 'total power', 'power', 'consumption',
                      'total consumption', 'energy consumption', 'energy',
                      'electricity consumption', 'electricity']

    has_regular = False
    for keyword in power_keywords:
        pattern = r'\b' + re.escape(keyword) + r'\b'
        for match in re.finditer(pattern, text_lower):
            start_pos = match.start()
            context_start = max(0, start_pos - 50)
            context = text_lower[context_start:start_pos]

            if 'specific' not in context:
                has_regular = True
                break

        if has_regular:
            break

    return has_specific and has_regular

def query_asks_for_specific_only(text):
    """
    Check if query asks ONLY for specific consumption (not regular).

    Parameters
    ----------
    text : str
        The query text

    Returns
    -------
    bool
        True if query asks only for specific version
    """
    text_lower = text.lower()

    specific_patterns = [
        r'specific\s+(?:\w+\s+){0,3}power',
        r'specific\s+(?:\w+\s+){0,3}consumption',
        r'specific\s+(?:\w+\s+){0,3}energy',
        r'specific\s+(?:\w+\s+){0,3}electricity'
    ]

    has_specific = any(re.search(pattern, text_lower) for pattern in specific_patterns)

    if not has_specific:
        return False

    return not query_asks_for_both_regular_and_specific(text)

def analyze_query_for_power_metrics(text):
    """
    Analyze the query to determine what power/consumption metrics are requested.

    Returns a dict with:
    - 'regular': True if regular power/consumption is requested
    - 'specific': True if specific power/consumption is requested

    Parameters
    ----------
    text : str
        The query text

    Returns
    -------
    dict
        {'regular': bool, 'specific': bool}
    """
    text_lower = text.lower()

    has_regular = False
    has_specific = False

    segments = re.split(r'[,;]|\sand\s|\sor\s', text_lower)

    for segment in segments:
        segment = segment.strip()

        power_related_keywords = ['power', 'consumption', 'energy', 'electricity']

        has_power_keyword = any(keyword in segment for keyword in power_related_keywords)

        if has_power_keyword:
            if 'specific' in segment:
                has_specific = True
            else:
                has_regular = True

    return {'regular': has_regular, 'specific': has_specific}

def _compute_all_aggregations_cumulative(subset_df, metric, aggregation, date_col, date_range, is_cumulative, text,count_and_list,count_and_list_threshold):
    """
    Compute cumulative aggregation results for one or more metrics.
    Handles both single-day and multi-day cumulative calculations.
    For multi-day ranges, daily cumulative values are computed and charts are generated;
    for single-day ranges, today's cumulative value is returned.

    Parameters
    ----------
    subset_df : pd.DataFrame
        Filtered dataset containing the metrics and datetime column.
    metric : list[str]
        List of metric names.
    aggregation : list or None
        Aggregation types (not used for cumulative computation).
    date_col : str
        Name of the datetime column.
    date_range : dict
        Date range with "from" and "to" timestamps.
    is_cumulative : dict
        Mapping of metric names to cumulative flags.
    text : str
        The query text

    Returns
    -------
    tuple
        ( dict of generated charts,
          dict of cumulative aggregation results per metric,
          str download token (empty if not applicable),
          bool flag_day )
    """
    agg_result = {}
    is_single_day = 0
    flag_day = False
    all_value_dfs = []
    chart_metrics = []

    for k in list(is_cumulative.keys()):
        is_cumulative[f"{k}_cumm"] = is_cumulative.pop(k)

    power_analysis = analyze_query_for_power_metrics(text)
    asks_for_regular = power_analysis['regular']
    asks_for_specific = power_analysis['specific']

    print("Query asks for regular power/consumption:", asks_for_regular)
    print("Query asks for specific power/consumption:", asks_for_specific)

    metrics_to_process = []
    for m in metric:
        base_metric = m.lower()
        is_power_related = ("power" in base_metric or "consumption" in base_metric)

        if is_power_related:
            if asks_for_regular:
                metrics_to_process.append((m, False))

            if asks_for_specific:
                metrics_to_process.append((m, True))
        else:
            metrics_to_process.append((m, False))

    for orig_m, compute_as_ratio in metrics_to_process:
        m = orig_m + "_cumm"

        if compute_as_ratio:
            clean_name = orig_m.replace("total ", "").strip()
            result_key = f"specific {clean_name}"
            chart_metric_name = f"specific {clean_name}"
        else:
            result_key = orig_m
            chart_metric_name = orig_m

        if result_key not in agg_result:
            agg_result[result_key] = []

        if is_cumulative.get(m, False):
            from_date = date_range.get("from")
            to_date = date_range.get("to")
            date_format = "%Y-%m-%d %H:%M:%S"
            fromdate = datetime.strptime(from_date, date_format).date()
            todate = datetime.strptime(to_date, date_format).date()
            is_single_day = abs((todate - fromdate).days)

            print("Metric:", m)
            print("Compute as ratio:", compute_as_ratio)

            denominator_metric = None
            unit = ""

            if compute_as_ratio:
                denominator_metric, unit = find_denominator_metric(subset_df, m)
                if denominator_metric:
                    print(f"Computing ratio: {m} / {denominator_metric}")

            if is_single_day > 1:
                value_df, value = compute_daily_cumulative(
                    subset_df, m, date_col, aggregation, denominator_metric
                )

                if compute_as_ratio:
                    clean_col_name = m.replace("total ", "").replace("_cumm", "").strip()
                    value_df = value_df.rename(columns={m: f"specific {clean_col_name}_cumm"})

                all_value_dfs.append(value_df)
                chart_metrics.append(chart_metric_name)

                formatted_date_range = _format_date_range_output(date_range)
                cumulative_result = {
                    "name": aggregation[0] if aggregation else "Total", #unit if denominator_metric else "",
                    "value": np.float64(value) if value is not None and not np.isnan(value) else None,
                    "date_range":formatted_date_range
                }
                agg_result[result_key].append(cumulative_result)
                flag_day = True
            else:
                value = compute_today_cumulative(subset_df, m, denominator_metric)
                formatted_date_range = _format_date_range_output(date_range)
                cumulative_result = {
                    "name": aggregation[0] if aggregation else "Total", #unit if denominator_metric else "",
                    "value": np.float64(value) if value is not None and not np.isnan(value) else None,
                    "date_range":formatted_date_range
                }
                flag_day = False
                agg_result[result_key].append(cumulative_result)

        else:
            orig_col = orig_m.lower()
            if orig_col in subset_df.columns:
                non_cumm_df = subset_df[[date_col, orig_col]].copy()
                non_cumm_agg = _compute_all_aggregations(non_cumm_df, [orig_col], aggregation, date_col, date_range)
                agg_result[orig_m] = non_cumm_agg.get(orig_m, [])
                all_value_dfs.append(non_cumm_df)
                chart_metrics.append(orig_m)
                flag_day = True

    if all_value_dfs:
        if len(all_value_dfs) == 1:
            value_df = all_value_dfs[0]
        else:
            value_df = all_value_dfs[0]
            for df in all_value_dfs[1:]:
                value_df = pd.merge(value_df, df, on="date", how='outer')
        value_df = value_df.rename(columns=lambda c: c.replace("_cumm", ""))

        chart_metrics = [m.replace("_cumm", "") for m in chart_metrics]
    else:
        value_df = pd.DataFrame()

    token = ""
    charts = {}

    print("Is it analytics question and condition here: ",count_and_list,count_and_list_threshold)
    if count_and_list:
        results={}
        for m in metric:
            result_data,result_status = compute_count_and_list_days(value_df, m, date_col, count_and_list_threshold)
            if result_status:
                days = result_data.pop("days", [])
                result_data["date_range"] = {
                    "from": date_range.get("from"),
                    "to": date_range.get("to")
                }
                results[m] = [result_data]

            else:
                charts = {}
                results = {}
                token = ""
                specific_status = False
                return charts, results, token, specific_status, "false"

        token =""
        charts = {}
        return charts, results, token, True, "false"

    if flag_day and not value_df.empty:
        token = str(uuid.uuid4())
        DF_STORE[token] = value_df #subset_df
        charts, chart_errors = _generate_all_charts(value_df, chart_metrics, date_col)

    print("Charts",charts)
    compare_status = should_enable_compare_status(agg_result,charts_data=charts)

    return charts, agg_result, token, True, compare_status

def _format_date_range_output(date_range):
    """
    Formats the date_range structure for the final output.
    - For single day with time: merge time into from/to
    - For multiple days with time: show time_range separately, dates only in from/to
    - For no time: use default times
    - Don't include time_range if null
    - Don't include days key if no days specified
    """
    if not date_range:
        return {"from": None, "to": None}

    from_val = date_range.get("from")
    to_val = date_range.get("to")
    time_val = date_range.get("time")
    days = date_range.get("day", [])

    from_date_only = from_val[:10] if from_val and len(from_val) >= 10 else from_val
    to_date_only = to_val[:10] if to_val and len(to_val) >= 10 else to_val

    is_single_day = (from_date_only == to_date_only) if (from_date_only and to_date_only) else False

    output = {
        "from": from_val,
        "to": to_val
    }

    if days and len(days) > 0:
        output["days"] = days

    if time_val and isinstance(time_val, dict) and time_val.get("start") and time_val.get("end"):
        if is_single_day:
            output["from"] = f"{from_date_only} {time_val['start']}"
            output["to"] = f"{to_date_only} {time_val['end']}"
        else:
            output["from"] = from_date_only
            output["to"] = to_date_only
            output["time_range"] = {
                "start": time_val["start"],
                "end": time_val["end"]
            }
    else:
        if from_val and len(from_val) == 10:
            output["from"] = f"{from_val} 00:00:00"
        if to_val and len(to_val) == 10:
            output["to"] = f"{to_val} 23:59:59"

    return output

def _dump_final_json(aggregation, metric, final_data):
    """
    Build the final JSON output structure.

    Parameters
    ----------
    aggregation : list or None
        List of aggregation types applied to the metrics.
    metric : list
        List of metric names included in the response.
    final_data : dict
        Dictionary containing the computed results and metadata.

    Returns
    -------
    dict
        Final JSON-ready dictionary combining aggregation, metric,
        and computed result data.
    """

    full_output = {
        "aggregation": aggregation,
        "metric": metric,
        **final_data
    }

def _normalize_metric_text(text: str) -> str:
    if not text:
        return text

    text = text.strip()

    text = re.sub(r'\bm3\b', 'm³', text, flags=re.IGNORECASE)

    replacements = {
        r'\bfm\b': 'FM',
        r'\bot1\b': 'OT1',
        r'\bntu\b': 'NTU',
        r'\bfb\b': 'FB',
        r'\bsbr\b': 'SBR',
    }

    for pattern, repl in replacements.items():
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

    text = re.sub(r'\b[pP]\s*[hH]\b', 'pH', text)

    text = re.sub(r'\b[kK][wW]\b', 'kW', text)
    text = re.sub(r'°\s*c', '°C', text, flags=re.IGNORECASE)

    text = re.sub(r'\bmm\b', 'mm', text, flags=re.IGNORECASE)

    return text

def _normalize_response_payload(obj):
    """
    Recursively normalize all string values inside dict/list payload.
    """
    if isinstance(obj, dict):
        return {
            _normalize_metric_text(k): _normalize_response_payload(v)
            for k, v in obj.items()
        }
    elif isinstance(obj, list):
        return [_normalize_response_payload(i) for i in obj]
    elif isinstance(obj, str):
        return _normalize_metric_text(obj)
    else:
        return obj

def format_numeric_values(data):
    """
    Recursively format all float values to 2 decimal places.
    """
    if isinstance(data, dict):
        return {k: format_numeric_values(v) for k, v in data.items()}

    elif isinstance(data, list):
        return [format_numeric_values(v) for v in data]

    elif isinstance(data, float):
        return round(data, 2)

    return data

def _save_compare_query(plant_id, metric, date_range, aggregation=None, is_cumulative=None, text=""):

    """
    Save the resolved plant_id, metric(s), aggregation and date range to a
    single shared JSON file when compare_status is "true". Overwrites on every new comparable query.

    File saved at: COMPARE_QUERY_FILE
    Only metrics present in COMPARE_COLUMNS are saved.
    """
    try:
        os.makedirs(os.path.dirname(COMPARE_QUERY_FILE), exist_ok=True)

        try:
            with open("/storage/database/column_alias.json", "r") as f:
                alias_data = json.load(f)
            compare_columns = [col.lower() for col in alias_data.get("COMPARE_COLUMNS", [])]
        except Exception as e:
            print(f"[compare_query] Failed to load COMPARE_COLUMNS: {e}")
            compare_columns = []

        filtered_metrics = []
        for m in metric:
            m_lower = m.lower()
            m_stripped = re.sub(r'^(specific|total)\s+', '', m_lower)
            for col in compare_columns:
                col_stripped = re.sub(r'^(specific|total)\s+', '', col)
                if (m_lower == col
                        or col in m_lower
                        or m_stripped == col_stripped
                        or col_stripped in m_stripped):
                    filtered_metrics.append(m)
                    break

        if not filtered_metrics:
            print(f"[compare_query] No comparable metrics found, skipping save.")
            return

        if is_cumulative and isinstance(is_cumulative, dict):
            is_cumulative_list = [
                m for m in filtered_metrics
                if is_cumulative.get(m)
                or is_cumulative.get(f"{m}_cumm")
                or any(
                    k.lower().rstrip("_cumm") == m.lower() and v
                    for k, v in is_cumulative.items()
                )
            ]
        else:
            is_cumulative_list = []

        payload = {
            "plant_id": plant_id,
            "metric": filtered_metrics,
            "aggregation": aggregation if aggregation else [],
            "is_cumulative": is_cumulative_list,
            "date_range": date_range,
            "text": text
        }

        with open(COMPARE_QUERY_FILE, "w") as f:
            json.dump(payload, f, indent=4)

        print(f"[compare_query] Saved → {COMPARE_QUERY_FILE}")

    except Exception as e:
        print(f"[compare_query] Failed to save: {e}")

def should_enable_compare_status(agg_result, charts_data=None):
    import json
    COMPARE_COLUMNS = []
    try:
        DATA_FILE = "/storage/database/column_alias.json"
        with open(DATA_FILE, "r") as f:
            alias_data = json.load(f)

        COMPARE_COLUMNS = [col.lower() for col in alias_data.get("COMPARE_COLUMNS", [])]

    except Exception as e:
        print(f"[should_enable_compare_status] Failed to load COMPARE_COLUMNS: {e}")
        return False

    print(COMPARE_COLUMNS)

    if not COMPARE_COLUMNS:
        return False

    if not isinstance(agg_result, dict):
        return False

    metric_matches = False

    for metric_key in agg_result.keys():
        metric_lower = metric_key.lower()
        metric_stripped = re.sub(r'^(specific|total)\s+', '', metric_lower)

        for compare_col in COMPARE_COLUMNS:
            compare_stripped = re.sub(r'^(specific|total)\s+', '', compare_col.lower())
            if (metric_lower == compare_col
                    or compare_col in metric_lower
                    or metric_stripped == compare_stripped
                    or compare_stripped in metric_stripped):
                metric_matches = True
                break

        if metric_matches:
            break
    print("Today is wednesday", metric_matches)
    if not metric_matches:
        return False

    if not charts_data or not isinstance(charts_data, dict):
        return False

    return True

@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle analytics query requests and return computed results.

    This API endpoint parses a natural-language query, resolves intent,
    metrics, aggregations, and date range, validates inputs, and returns
    either real-time or historical analytics results. It supports process,
    boolean, cumulative, and aggregation-based queries with early exits
    for invalid or unsupported cases.

    Input (JSON)
    ------------
    {
        "text": str,
        "plant_id": str,
        "context": str
    }

    Returns (JSON)
    --------------
    Success:
    {
        "status": "success",
        "data": [],
        "result": dict,
        "token": str (optional)
    }

    Error:
    {
        "status": "error",
        "errors": list[str]
    }

    Notes
    -----
    - Supports real-time queries when only a 'to' timestamp is provided.
    - Performs early exits for process, boolean, and real-time intents.
    - Validates metrics, date range, and aggregation compatibility.
    - Generates charts, aggregations, and cumulative metrics when applicable.
    """

    text = request.json.get("text", "").lower()
    plant_id = request.json.get("plant_id", "")
    context=request.json.get("context","")

    db=get_db_by_plant_id(plant_id)
    database_name=db.get("database_name")
    database_location=db.get("database_location")
    database_location=ANALYTICS_DIR + database_location   #15/01/2026

    result = parse_query(text,plant_id,context)

    print("\n Intent extraction result: ", result)
    status = result["metric_resolution"]["status"]

    if "error" in result:
        suggestions = result["suggestions"]
        error_text = result["error"]
        return jsonify({
            "status": "failure",
            "reason": error_text,
            "suggestions": suggestions
            })

    if status == "confirmed":
        metric = result["metric_resolution"]["columns"]

    elif status == "clarification_needed":
        if result["metric_resolution"]["options"]:
            return jsonify({
            "status": "success",
            "data": [],
            "result": [],
            "status": status,
            "options": result["metric_resolution"]["options"]})
        else:

            error_text = "Invalid question, Cannot return any response for this. Please use the suggested questions"
            return _generate_question_suggestions(text,error_text,plant_id)

    else:
        error_text = "Invalid metric, Please select from available metrics"
        return _generate_question_suggestions(text,error_text,plant_id)

    print("\n --- Debug Info ---")
    print("Resolved metrics:", metric)
    print("Condition:", result.get("condition"))
    print("Condition text:", result.get("condition_text"))
    print("Intent:", result.get("intent"))
    print("Date range:", result.get("date_range"))

    aggregation = result.get("aggregation")
    date_range = result.get("date_range")

    intent = result.get("intent")  #24/12/2025

    print("\n--- Extracted Info ---")
    print("Intent:", intent)    #24/12/2025
    print("Aggregation:", aggregation)
    print("Metric:", metric)
    print("Date range:", date_range)
    print("----------------------\n")

    missing = []

    missing_fields = _validate_input_parameters(aggregation, metric, date_range)

    if missing_fields:
        text = request.json.get("text", "").lower()
        if "metric" in missing_fields:
             error_text = "Metric is invalid"
             return _generate_question_suggestions(text,error_text,plant_id)
        if "date_range" in missing_fields:
            error_text="Date is not mentioned"
            date_flag=True
            return _generate_question_suggestions(text,error_text,plant_id,date_flag,intent)

    matches = [x for x in metric if x in set(GANTT_CHART_PARAMETERS)]
    if matches:
        print("Lets see here")
        return handle_process_gantt(text,result,date_range,matches,database_location)

    if intent == "boolean" and len(aggregation)==0:
        return handle_boolean_question(result, database_location)
    if intent == "boolean" and len(aggregation) > 0:
        error_text = f"We cannot perform aggregation on boolean parameter: {', '.join(metric)}"
        return _generate_question_suggestions(text, error_text, plant_id,intent="boolean")

    is_realtime, realtime_error = _is_realtime_mode(date_range)
    if realtime_error and is_realtime:
        return _create_error_response([realtime_error], 400)

    if is_realtime:
        return _handle_realtime_request(date_range, metric, database_location)

    df, date_col = load_dataset(csv_path=database_location)
    if df is None:
        return _create_error_response(["Dataset not available"], 500)

    filtered_df, flagged_reason = filter_dataset_by_date(df, date_col, date_range)
    if filtered_df is None:
        return _create_error_response([flagged_reason], 500)

    if invalid_metrics := [m.lower() for m in metric if ("specific" not in m.lower()) and (m.lower() not in filtered_df.columns)]:
        text = request.json.get("text", "").lower()
        error_text="Invalid metric parameter"
        return _generate_question_suggestions(text,error_text,plant_id)

    is_cumulative_map = result.get("is_cumulative", {})
    is_cumulative = any(is_cumulative_map.values())
    count_and_list = result.get("count_and_list", False)
    count_and_list_threshold = result.get("threshold", False)

    if is_cumulative:
            charts, agg_result, token, specific_status, compare_status = _compute_all_aggregations_cumulative(
            filtered_df,
            metric,
            aggregation,
            date_col,
            date_range,
            result.get("is_cumulative", {}),
            text,
            count_and_list,
            count_and_list_threshold
            )
            if specific_status:
                if compare_status == True or "specific" in text.lower():
                    formatted_dr = _format_date_range_output(date_range)
                    _save_compare_query(plant_id, metric, formatted_dr, aggregation=aggregation, is_cumulative=result.get("is_cumulative", {}), text=text)

                return _create_success_response(charts, agg_result, token, compare_status=compare_status)
            else:
                return _create_error_response(["Cannot give ans for this question"],400)

    metric = [item.lower() for item in metric]

    subset_df = filtered_df[[date_col] + metric].copy()

    empty_metrics = [
        m for m in metric
        if subset_df[m].dropna().empty
    ]

    if empty_metrics:
        return _create_error_response(
            [f"No data available for metric(s): {', '.join(empty_metrics)} in the selected date range"],
            400
        )

    token = str(uuid.uuid4())
    DF_STORE[token] = subset_df

    charts, chart_errors = _generate_all_charts(subset_df, metric, date_col)

    if chart_errors:
        print(f"[CHART GENERATION WARNINGS]: {chart_errors}")

        line_data = charts.get('line', [])

    agg_result = _compute_all_aggregations(subset_df, metric, aggregation, date_col, date_range)

    line_data = charts.get('line', [])

    if line_data:

        all_single = all(
            len(entry.get('x', [])) == 1 and len(entry.get('y', [])) == 1
            for entry in line_data
        )

        if all_single:
            charts={}
            agg_result = {
                entry['name']: {
                    'name': entry['x'][0],
                    'value': entry['y'][0]
                }
                for entry in line_data
            }

    agg_result = format_numeric_values(agg_result)
    final_data = {
        "result": agg_result,
        "date_range": _format_date_range_output(date_range),
        **charts
    }

    compare_status = should_enable_compare_status(agg_result, charts_data=charts)

    if compare_status == True:
        formatted_dr = _format_date_range_output(date_range)
        _save_compare_query(plant_id, metric, formatted_dr, aggregation=aggregation, is_cumulative={}, text=None)

    return _create_success_response(final_data, agg_result, token, compare_status=compare_status)

@app.route("/login", methods=["POST"])
def api_fetch_by_user_name():
    return fetch_by_user_name()

@app.route("/autocomplete", methods=["POST"])
def api_autocomplete():
    from Chatbot_Analytics.autocomplete import SmartAutocomplete
    text = request.json.get("text", "")
    autocomplete = SmartAutocomplete()
    return autocomplete.get_suggestions(text)

@app.route("/sample_questions/<int:plant_id>", methods=["GET"])
def api_sample_questions(plant_id):
    return sample_questions_details(plant_id)

@app.route("/download/<token>", methods=["GET"])
def download_excel(token):
    """
    Download a previously generated dataset as an Excel file.

    Parameters
    ----------
    token : str
        Download token referencing a stored DataFrame.

    Returns
    -------
    flask.Response
        Excel file download response if the token is valid,
        otherwise an error response.
    """

    if token not in DF_STORE:
        return jsonify({"error": "Retry to get the excel file"}), 404

    df = DF_STORE[token]

    DF_STORE.pop(token, None)
    output = BytesIO()
    df.to_excel(output, index=False)
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name="result.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

@app.route("/")
def home():
    return {"status": "ok"}
@app.route("/get_compare_plants", methods=["POST"])
def api_compare():
    """
    Returns plants with per-metric availability.
    A plant is included if it has AT LEAST ONE of the metrics.
    Each plant entry shows which metrics are available and which are not,
    so the frontend can disable specific metric traces for that plant.
    """
    validation_response = validate_multi_plant_compare()
    if validation_response[1] != 200:
        return validation_response

    validated = validation_response[0].get_json()

    context_path = COMPARE_QUERY_FILE
    try:
        with open(context_path, "r") as f:
            ctx = json.load(f)
        metric = ctx.get("metric", [])
    except Exception:
        metric = []

    if not metric:
        return validation_response[0], 200

    def check_plant_metrics(pid, metric_list):
        """Returns { metric: True/False } for each metric in the list."""
        db_info = get_db_by_plant_id(pid)
        if not db_info:
            return {m: False for m in metric_list}
        loc = ANALYTICS_DIR+ db_info.get("database_location", "")
        df_check, _ = load_dataset(csv_path=loc)
        if df_check is None:
            return {m: False for m in metric_list}
        csv_cols = [c.lower() for c in df_check.columns]
        result = {}
        for m in metric_list:
            m_low = m.lower().strip()
            result[m] = (
                m_low in csv_cols
                or any(m_low in col for col in csv_cols)
                or any(len(col) > 4 and col in m_low for col in csv_cols)
            )
        return result

    all_plants  = validated.get("plant_list", [])
    default_pid = validated.get("default_plant_id")

    compatible_plants = []
    skipped_plants    = []

    for plant in all_plants:
        pid           = plant["plant_id"]
        metric_status = check_plant_metrics(pid, metric)
        has_any       = any(metric_status.values())

        if pid == default_pid or has_any:
            full_detail = {
                "plant_id":            pid,
                "plant_name":          plant.get("plant_name", pid),
                "available_metrics":   [m for m, ok in metric_status.items() if ok],
                "unavailable_metrics": [m for m, ok in metric_status.items() if not ok]
            }
            print(f"[get_compare_plants] compatible: {full_detail}")
            compatible_plants.append({
                "plant_id":   pid,
                "plant_name": plant.get("plant_name", pid)
            })
        else:
            skip_detail = {
                "plant_id":   pid,
                "plant_name": plant.get("plant_name", pid),
                "reason":     f"None of the metrics {metric} found in this plant"
            }
            print(f"[get_compare_plants] skipped: {skip_detail}")
            skipped_plants.append(skip_detail)

    print(f"[get_compare_plants] metric_filter: {metric}")
    print(f"[get_compare_plants] skipped_plants: {skipped_plants}")

    return jsonify({
        "status":     "success",
        "plant_list": compatible_plants
    }), 200

@app.route("/predict_multi_plant", methods=["POST"])
def predict_multi_plant():
    payload = request.json or {}

    user_name          = payload.get("user_name")
    user_email         = payload.get("user_email")
    default_plant_id   = payload.get("default_plant_id")
    selected_plant_ids = payload.get("selected_plant_ids", [])

    if not user_name or not user_email:
        return jsonify({"status": "failure", "reason": "user_name and user_email required"}), 400

    if not default_plant_id or not selected_plant_ids:
        return jsonify({"status": "failure", "reason": "default_plant_id and selected_plant_ids required"}), 400

    default_plant_id   = str(default_plant_id).strip()
    selected_plant_ids = [str(pid).strip() for pid in selected_plant_ids]

    validation_response = validate_multi_plant_compare(payload={
        "user_name":        user_name,
        "user_email":       user_email,
        "default_plant_id": default_plant_id,
        "plant_id_list":    selected_plant_ids
    })
    if validation_response[1] != 200:
        return validation_response

    validated = validation_response[0].get_json()

    plant_names = {
        item["plant_id"]: item["plant_name"]
        for item in validated.get("plant_list", [])
        if item.get("plant_name")
    }
    if validated.get("default_plant_name"):
        plant_names[default_plant_id] = validated["default_plant_name"]

    def get_plant_name(pid):
        """Return plant name for pid, fallback to pid string."""
        return plant_names.get(str(pid), str(pid))

    context_path = COMPARE_QUERY_FILE
    try:
        with open(context_path, "r") as f:
            ctx = json.load(f)

        metric        = ctx.get("metric")
        date_range    = ctx.get("date_range")
        agg_type      = ctx.get("aggregation", "none")
        is_cumulative = ctx.get("is_cumulative", [])
        query_text    = ctx.get("text", "")

        if not metric or not date_range:
            return jsonify({"status": "failure", "reason": "Missing metric or date_range in compare_query.json"}), 400

        open(context_path, "w").close()

    except FileNotFoundError:
        return jsonify({"status": "failure", "reason": "compare_query.json not found. Please run a /predict query first."}), 404
    except Exception as e:
        return jsonify({"status": "failure", "reason": f"Error reading compare_query.json: {str(e)}"}), 500

    plant_databases = {}
    for pid in selected_plant_ids + [default_plant_id]:
        db_info = get_db_by_plant_id(pid)
        if db_info:
            plant_databases[pid] = {
                "database_name":     db_info.get("database_name"),
                "database_location": ANALYTICS_DIR + db_info.get("database_location", ""),
                "plant_label":      get_plant_name(pid)
            }
        else:
            plant_databases[pid] = {"error": "No database mapping found"}

    def _plant_is_compatible(pid, metric_list, dr):
        db_info = get_db_by_plant_id(pid)
        if not db_info:
            return False, "No DB mapping found"
        loc = ANALYTICS_DIR + db_info.get("database_location","")
        df_check, dc = load_dataset(csv_path=loc)
        if df_check is None:
            return False, "Cannot load dataset"
        df_check.columns = [c.lower() for c in df_check.columns]
        dc = dc.lower()
        csv_cols = df_check.columns.tolist()

        any_metric_found = False
        for m in metric_list:
            m_low = m.lower().strip()
            if (m_low in csv_cols
                    or any(m_low in col for col in csv_cols)
                    or any(len(col) > 4 and col in m_low for col in csv_cols)):
                any_metric_found = True
                break
        if not any_metric_found:
            return False, f"None of the metrics {metric_list} found in this plant"

        try:
            df_check[dc] = pd.to_datetime(df_check[dc])
            csv_min  = df_check[dc].min()
            csv_max  = df_check[dc].max()
            req_from = pd.to_datetime(dr.get("from"))
            req_to   = pd.to_datetime(dr.get("to"))
            if req_from > csv_max or req_to < csv_min:
                return False, (
                    f"No data in requested range "
                    f"({dr.get('from')} – {dr.get('to')}). "
                    f"Available: {csv_min.strftime('%Y-%m-%d')} – {csv_max.strftime('%Y-%m-%d')}"
                )
        except Exception:
            pass
        return True, None

    compatible_pids   = []
    incompatible_info = {}
    for pid in selected_plant_ids:
        ok, reason = _plant_is_compatible(pid, metric, date_range)
        if ok:
            compatible_pids.append(pid)
        else:
            incompatible_info[pid] = {
                "skipped":    True,
                "plant_name": get_plant_name(pid),
                "reason":     reason
            }

    all_pids  = [default_plant_id] + compatible_pids
    per_plant = {}
    for pid in all_pids:
        per_plant[pid] = run_single_plant_prediction(
            plant_id=pid,
            metric=metric,
            date_range=date_range,
            aggregation=agg_type,
            is_cumulative=is_cumulative,
            text=query_text
        )

    def plant_has_metric(r, m_name):
        return "error" not in r and m_name in r.get("available_metrics", [])

    all_produced_metrics = []
    for pid in all_pids:
        r = per_plant.get(pid, {})
        for m in r.get("available_metrics", []):
            if m not in all_produced_metrics:
                all_produced_metrics.append(m)

    show_metrics    = []
    dropped_metrics = {}

    for m in all_produced_metrics:
        plants_with_metric = [pid for pid in all_pids if plant_has_metric(per_plant.get(pid, {}), m)]
        missing_plants     = [get_plant_name(pid) for pid in all_pids if not plant_has_metric(per_plant.get(pid, {}), m)]

        if len(plants_with_metric) >= 2:
            show_metrics.append(m)
            if missing_plants:
                dropped_metrics[m] = f"'{m}' is not available in {', '.join(missing_plants)} — excluded from this metric's chart"
        else:
            dropped_metrics[m] = f"'{m}' is only available in {len(plants_with_metric)} plant — not enough to compare"

    chart_types   = ["line", "bar", "scatter", "histogram", "heatmap"]
    merged_charts = {ct: {} for ct in chart_types}

    for ct in chart_types:
        for m_name in show_metrics:
            merged_charts[ct][m_name] = []
            for pid in all_pids:
                r = per_plant.get(pid, {})
                if not plant_has_metric(r, m_name):
                    continue
                pname          = get_plant_name(pid)
                available_mets = r.get("available_metrics", [])
                available_cols = r.get("available_cols", [])
                resolved_col   = available_cols[available_mets.index(m_name)]
                for trace in r.get("charts", {}).get(ct, []):
                    trace_name = trace.get("name", "").lower()
                    match_names = {resolved_col.lower(), m_name.lower(),
                                   resolved_col.lower().replace("_cumm", ""),
                                   m_name.lower().replace("_cumm", "")}
                    if trace_name not in match_names:
                        continue
                    clean_trace = {
                        "name": pname,
                        "type": trace.get("type", ct),
                        "x":    trace.get("x", []),
                        "y":    trace.get("y", [])
                    }
                    if "freq" in trace:
                        clean_trace["freq"] = trace["freq"]
                    if "mode" in trace:
                        clean_trace["mode"] = trace["mode"]
                    merged_charts[ct][m_name].append(clean_trace)
                    break

    result = {}
    for m in show_metrics:
        agg_names_seen = []
        common_date_range = None
        for pid in all_pids:
            r = per_plant.get(pid, {})
            if not plant_has_metric(r, m):
                continue
            available_mets = r.get("available_metrics", [])
            available_cols = r.get("available_cols", [])
            col            = available_cols[available_mets.index(m)]
            agg_list       = r.get("result", {}).get(col, [])
            for agg_item in agg_list:
                agg_name = agg_item.get("name")
                if agg_name and agg_name not in agg_names_seen:
                    agg_names_seen.append(agg_name)
                if not common_date_range and agg_item.get("date_range"):
                    common_date_range = agg_item.get("date_range")

        aggregations = []
        for agg_name in agg_names_seen:
            details = []
            for pid in all_pids:
                pname = get_plant_name(pid)
                r     = per_plant.get(pid, {})

                if not plant_has_metric(r, m):
                    details.append({
                        "plant_name": pname,
                        "value":      f"'{m}' is not available for this plant"
                    })
                    continue

                available_mets = r.get("available_metrics", [])
                available_cols = r.get("available_cols", [])
                col            = available_cols[available_mets.index(m)]
                agg_list       = r.get("result", {}).get(col, [])
                matched        = next((a for a in agg_list if a.get("name") == agg_name), None)
                details.append({
                    "plant_name": pname,
                    "value":      matched.get("value") if matched else f"'{agg_name}' not available for this plant"
                })

            aggregations.append({
                "name":    agg_name,
                "details": details
            })

        result[m] = {
            "date_range":   common_date_range,
            "aggregations": aggregations
        }

    return jsonify({
        "status": "success",
        "data":   merged_charts,
        "result": result
    }), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)