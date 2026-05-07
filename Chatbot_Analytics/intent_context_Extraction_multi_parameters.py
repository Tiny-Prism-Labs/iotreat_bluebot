import re
import json
from datetime import datetime, timedelta, date
from calendar import monthrange
from typing import List, Dict, Optional, Tuple, Any

import pytz
from recognizers_date_time import DateTimeRecognizer
from recognizers_text import Culture
import nltk
from word2number import w2n

ANALYTICS_DIR = "/storage"
DATA_FILE = ANALYTICS_DIR +"/database/column_alias.json"

AGG_SYNONYMS = {
    "average": ["average", "avg", "mean"],
    "sum": ["sum", "total"],
    "maximum": ["max", "maximum", "highest"],
    "minimum": ["min", "minimum", "lowest"],
}

WEEKDAYS = {
    "sun": ["sun", "sunday", "sundays"],
    "mon": ["mon", "monday", "mondays", "mons"],
    "tue": ["tue", "tues", "tuesday", "tuesdays"],
    "wed": ["wed", "weds", "wednesday", "wednesdays"],
    "thu": ["thu", "thur", "thurs", "thursday", "thursdays"],
    "fri": ["fri", "friday", "fridays"],
    "sat": ["sat", "saturday", "saturdays"],
}

WEEKDAY_INDEX = {
    "sun": 0,
    "mon": 1,
    "tue": 2,
    "wed": 3,
    "thu": 4,
    "fri": 5,
    "sat": 6,
}

BOOLEAN_FEEDBACK_TYPES = {
    "run": ["run", "running"],
    "trip": ["trip", "tripped", "fault"],
    "bypass": ["bypass", "manual mode"]
}

IST = pytz.timezone("Asia/Kolkata")
DATE_FMT = "%Y-%m-%d"
FULL_FMT = "%Y-%m-%d %H:%M:%S"
TIME_FMT = "%H:%M:%S"

def now_ist() -> datetime:
    """
    Returns the current datetime localized to IST timezone.
    """
    return datetime.now(tz=IST)

def fmt_full(dt: datetime) -> str:
    """
    Formats a datetime into full timestamp string (YYYY-MM-DD HH:MM:SS).
    """
    return dt.astimezone(IST).strftime(FULL_FMT)

def fmt_date(dt: datetime) -> str:
    """
    Formats a datetime into date-only string (YYYY-MM-DD).
    """
    return dt.astimezone(IST).strftime(DATE_FMT)

def get_week_sunday(dt: datetime) -> date:
    """
    Given a datetime, returns the Sunday of the same week.
    """
    return (dt - timedelta(days=(dt.weekday() + 1) % 7)).date()

def normalize_time(t: str) -> Optional[str]:
    """
    Normalizes human-readable time expressions into HH:MM:SS format.
    """
    t = t.lower().replace(".", "").strip()
    t = re.sub(r"(\d)\s+(am|pm)$", r"\1\2", t)
    for f in ("%I:%M%p", "%I%p", "%H:%M"):
        try:
            return datetime.strptime(t, f).strftime(TIME_FMT)
        except ValueError:
            pass
    return None

def load_column_aliases(plant_id) -> Dict[str, Dict[str, List[str]]]:
    """
    Loads column aliases for a specific plant from configuration JSON.

    Returns structured dictionaries for analytics, boolean, cumulative,
    and feedback-specific aliases.
    """
    try:
        with open(DATA_FILE, "r") as f:
            data = json.load(f)
    except Exception:
        return {
            "column_aliases_analytics": {},
            "column_aliases_boolean": {}
        }

    for plant in data.get("plants", []):
        if plant.get("plant_id") == plant_id:
            return {
                "column_aliases_analytics": plant.get("COLUMN_ALIASES_ANALYTICS", {}),
                "column_aliases_boolean": plant.get("COLUMN_ALIASES_BOOLEAN", {}),
                "column_aliases_cumulative": plant.get("COLUMN_ALIASES_CUMULATIVE", {}),
                "column_aliases_boolean_feedback":plant.get("COLUMN_ALIASES_BOOLEAN_FEEDBACK",{}),
                "column_aliases_boolean_bypass":plant.get("COLUMN_ALIASES_BOOLEAN_BYPASS",{}),
                "column_aliases_boolean_trip":plant.get("COLUMN_ALIASES_BOOLEAN_TRIP",{})
            }

    return {
        "column_aliases_analytics": {},
        "column_aliases_boolean": {}
    }

def remove_column_text_from_query(query: str,matched_columns: List[str],column_aliases: Dict[str, List[str]]) -> str:
        """
        Removes resolved column names and aliases from query text
        to avoid interference with aggregation or date parsing.
        """
        q = normalize(query)

        for col in matched_columns:
            col_norm = normalize(col.replace("_", " "))
            q = re.sub(rf"\b{re.escape(col_norm)}\b", " ", q)

            for alias in column_aliases.get(col, []):
                alias_norm = normalize(alias)
                q = re.sub(rf"\b{re.escape(alias_norm)}\b", " ", q)

        return re.sub(r"\s+", " ", q).strip()

class ColumnResolver:
    """
    Resolves user query phrases to known metric columns using:
    - Exact column match
    - Alias phrase matching
    - Scoring fallback

    Supports clarification when ambiguity exists.
    """

    SINGLE_CONF = 0.75
    GAP_CONF = 0.25
    MIN_SCORE = 0.5

    def __init__(
        self,
        query: str,
        column_aliases: Dict[str, List[str]],
        column_aliases_analytics: Dict[str, List[str]],
        column_aliases_boolean: Dict[str, List[str]],
    ):
        self.q_norm = normalize(query)
        self.column_aliases = column_aliases
        self.column_aliases_analytics = column_aliases_analytics
        self.column_aliases_boolean = column_aliases_boolean
        self.alias_index = self._build_alias_index()

    def _build_alias_index(self) -> Dict[str, List[str]]:
        """
        Builds a reverse lookup index: alias → columns.
        """
        index: Dict[str, List[str]] = {}
        for col, aliases in self.column_aliases.items():
            for a in aliases:
                a_norm = normalize(a)
                index.setdefault(a_norm, []).append(col.lower())
        return index

    def extract_continuous_phrases(self,text: str, min_words: int = 2) -> List[str]:
        """
        Extracts all continuous word phrases from text.
        Used for phrase-level alias matching.
        """
        words = normalize(text).split()
        phrases = []

        for i in range(len(words)):
            for j in range(i + min_words, len(words) + 1):
                phrases.append(" ".join(words[i:j]))

        return sorted(phrases, key=lambda x: len(x.split()), reverse=True)

    def _infer_intent(self, column: str) -> str:
        """
        Determines whether a column is analytics or boolean.
        """
        col = column.lower()

        analytics_keys = {k.lower() for k in self.column_aliases_analytics}
        boolean_keys   = {k.lower() for k in self.column_aliases_boolean}
        if column in boolean_keys:
            return "boolean"
        if column in analytics_keys:
            return "analytics"
        return "analytics"

    def resolve(self, condition) -> Dict[str, Any]:
        """
        Resolves column matches from the query against the full alias dictionary.

        All comparisons lowercased. Only 3 return statuses: confirmed / clarification_needed / no_match.
        """
        cond_intent = "boolean" if condition else "analytics"
        q = self.q_norm

        try:
            from nltk.stem import WordNetLemmatizer
            _lemmatizer = WordNetLemmatizer()
            def _singularize(text: str) -> str:
                """Lemmatize each word to its singular/base form using NLTK."""
                return " ".join(_lemmatizer.lemmatize(w, pos='n') for w in text.split())
        except ImportError:
            def _singularize(text: str) -> str:
                """Fallback rule-based singularization when NLTK not available."""
                irregulars = {
                    'analyses': 'analysis', 'bases': 'basis', 'crises': 'crisis',
                    'criteria': 'criterion', 'data': 'datum', 'diagnoses': 'diagnosis',
                    'indices': 'index', 'matrices': 'matrix', 'phenomena': 'phenomenon',
                    'syntheses': 'synthesis', 'theses': 'thesis', 'children': 'child',
                    'feet': 'foot', 'teeth': 'tooth', 'geese': 'goose',
                    'men': 'man', 'women': 'woman', 'mice': 'mouse', 'people': 'person',
                }
                words = text.split()
                result = []
                for word in words:
                    if word in irregulars:
                        result.append(irregulars[word])
                    elif len(word) > 4 and word.endswith('ies'):
                        result.append(word[:-3] + 'y')
                    elif len(word) > 4 and word.endswith('ves'):
                        result.append(word[:-3] + 'f')
                    elif len(word) > 4 and word.endswith('oes'):
                        result.append(word[:-2])
                    elif len(word) > 4 and (word.endswith('xes') or word.endswith('shes')
                                            or word.endswith('ches') or word.endswith('sses')):
                        result.append(word[:-2])
                    elif len(word) > 3 and word.endswith('s') and not word.endswith('ss') and not word.endswith('us'):
                        result.append(word[:-1])
                    else:
                        result.append(word)
                return " ".join(result)

        aliases_lower: Dict[str, List[str]] = {}
        for col, alias_list in self.column_aliases.items():
            col_lower = col.lower()
            aliases_lower[col_lower] = [normalize(a) for a in alias_list]

        def _subphrases(text: str) -> List[str]:
            """All contiguous sub-phrases of text with 2+ words, longest first.
            Single words excluded — too generic and cause false matches.
            Exception: single-word alias values are kept as-is since they are
            intentionally registered (e.g. 'ph', 'process').
            """
            words = text.split()
            phrases = []
            for i in range(len(words)):
                for j in range(i + 2, len(words) + 1):
                    phrases.append(" ".join(words[i:j]))
            return sorted(phrases, key=lambda x: len(x.split()), reverse=True)

        phrase_to_cols: Dict[str, set] = {}

        for col_lower, alias_list in aliases_lower.items():
            col_key_source = col_lower.replace("_", " ")
            for phrase in _subphrases(col_key_source):
                phrase_to_cols.setdefault(phrase, set()).add(col_lower)

            for alias in alias_list:
                if len(alias.split()) == 1:
                    phrase_to_cols.setdefault(alias, set()).add(col_lower)
                else:
                    for phrase in _subphrases(alias):
                        phrase_to_cols.setdefault(phrase, set()).add(col_lower)

        all_phrases_sorted = sorted(
            phrase_to_cols.keys(),
            key=lambda x: len(x.split()),
            reverse=True
        )

        matched_terms: List[Tuple[str, set]] = []
        consumed_cols: set = set()
        consumed_words: set = set()

        for phrase in all_phrases_sorted:
            phrase_sing = _singularize(phrase)
            q_sing = _singularize(q)
            if not re.search(r'(?<![a-z])' + re.escape(phrase_sing) + r'(?![a-z])', q_sing):
                continue

            phrase_words = set(phrase.split())
            if phrase_words.issubset(consumed_words):
                continue

            cols = phrase_to_cols[phrase]

            if cols.issubset(consumed_cols):
                continue

            matched_terms.append((phrase, cols))
            consumed_cols.update(cols)
            consumed_words.update(phrase_words)

        if not matched_terms:
            return {"status": "no_match"}

        all_col_sets = [cols for _, cols in matched_terms]

        intersected = all_col_sets[0].copy()
        for s in all_col_sets[1:]:
            intersected &= s

        if not intersected:
            if len(all_col_sets) >= 2:
                all_disjoint_singletons = (
                    all(len(s) == 1 for s in all_col_sets)
                    and len(set().union(*all_col_sets)) == len(all_col_sets)
                )
                if all_disjoint_singletons:
                    confirmed_cols = list(set().union(*all_col_sets))
                    return {
                        "status": "confirmed",
                        "columns": confirmed_cols
                    }

                pairwise_union: set = set()
                for i in range(len(all_col_sets)):
                    for j in range(i + 1, len(all_col_sets)):
                        pair_intersect = all_col_sets[i] & all_col_sets[j]
                        if pair_intersect:
                            pairwise_union.update(pair_intersect)
                final_cols = pairwise_union if pairwise_union else set().union(*all_col_sets)
            else:
                final_cols = all_col_sets[0]
        else:
            final_cols = intersected

        if not final_cols:
            return {"status": "no_match"}

        def _make_option(col: str) -> dict:
            return {
                "label": col.replace("_", " ").title(),
                "column": col,
                "intent": self._infer_intent(col)
            }

        def _sorted_options(cols) -> list:
            return sorted(
                [_make_option(c) for c in cols],
                key=lambda x: (x["label"].lower(), x["column"].lower())
            )

        if len(final_cols) == 1:
            return {
                "status": "confirmed",
                "columns": list(final_cols)
            }

        return {
            "intent": cond_intent,
            "status": "clarification_needed",
            "options": _sorted_options(final_cols)
        }

def normalize(text: str) -> str:
    """
    Normalizes text by lowercasing and removing non-alphanumeric characters.
    """
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

class QueryParser:
    """
    Orchestrates full query parsing:
    - Metric resolution
    - Intent classification
    - Date & time extraction
    - Aggregation detection
    - Boolean condition handling
    """
    def __init__(self, query: str, plant_id, context: Optional[Dict] = None):
        """
        Initializes the QueryParser with query text, plant context,
        and optional conversational state.

        Args:
            query (str): Raw user query text.
            plant_id: Identifier used to load plant-specific column aliases.
            context (Optional[Dict]): Conversational context
                (e.g., previously selected columns).
        """
        self.query = query
        self.q = query.lower()
        self.context = context or {}
        self.now = now_ist()

        aliases = load_column_aliases(plant_id)
        self.column_aliases_analytics = aliases.get("column_aliases_analytics", {})
        self.column_aliases_boolean = aliases.get("column_aliases_boolean", {})
        self.column_aliases_cumulative = aliases.get("column_aliases_cumulative", {})

        self.column_aliases_boolean_feedback=aliases.get("column_aliases_boolean_feedback",{})
        self.column_aliases_boolean_bypass = aliases.get("column_aliases_boolean_bypass",{})
        self.column_aliases_boolean_trip = aliases.get("column_aliases_boolean_trip",{})

        self.all_column_aliases = {
            **self.column_aliases_analytics,
            **self.column_aliases_boolean
        }

    def extract_count_and_list_intent(self) -> bool:
        """
        Detects if the query asks for count and list of days/dates.

        Returns:
            bool: True if query asks for count and list
        """
        patterns = [
            r'\bcount\s+and\s+list\b',
            r'\blist\s+and\s+count\b',
            r'\bhow\s+many\s+days\b.*\blist\b',
            r'\blist\s+.*\bdays\b.*\bcount\b',
            r'\bcount\s+.*\bdays\b.*\blist\b',
            r'\blist\s+of\s+days\b',
            r'\bwhich\s+days\b'
        ]

        return any(re.search(pattern, self.q) for pattern in patterns)

    def extract_threshold_condition(self) -> Optional[Dict[str, Any]]:
        """
        Extracts threshold conditions like "more than 50", "less than 100", etc.

        Returns:
            Optional[Dict]: {"operator": str, "value": float, "unit": str} or None
        """
        patterns = [
            (r'more\s+than\s+(\d+(?:\.\d+)?)\s*(\w+)?', '>'),
            (r'greater\s+than\s+(\d+(?:\.\d+)?)\s*(\w+)?', '>'),
            (r'above\s+(\d+(?:\.\d+)?)\s*(\w+)?', '>'),
            (r'less\s+than\s+(\d+(?:\.\d+)?)\s*(\w+)?', '<'),
            (r'below\s+(\d+(?:\.\d+)?)\s*(\w+)?', '<'),
            (r'equal\s+to\s+(\d+(?:\.\d+)?)\s*(\w+)?', '=='),
            (r'exactly\s+(\d+(?:\.\d+)?)\s*(\w+)?', '=='),
            (r'at\s+least\s+(\d+(?:\.\d+)?)\s*(\w+)?', '=='),
            (r'till\s+(\d+(?:\.\d+)?)\s*(\w+)?', '<='),
            (r'between\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\s*(\w+)?', 'between'),
        ]

        for pattern, operator in patterns:
            match = re.search(pattern, self.q)
            if match:
                if operator == 'between':
                    return {
                        "operator": operator,
                        "min_value": float(match.group(1)),
                        "max_value": float(match.group(2)),
                        "unit": match.group(3) if match.lastindex >= 3 else None
                    }
                else:
                    return {
                        "operator": operator,
                        "value": float(match.group(1)),
                        "unit": match.group(2) if match.lastindex >= 2 else None
                    }

        return None

    def get_cumulative_info(self, columns: List[str]) -> Dict[str, bool]:
        """
        Determines whether each resolved metric is cumulative.

        Args:
            columns (List[str]): Resolved column names.

        Returns:
            Dict[str, bool]: Mapping of column → is_cumulative flag.
        """
        cumulative_cols = {
            c.lower()
            for c in self.column_aliases_cumulative
        }

        return {
            col: col.lower() in cumulative_cols
            for col in columns
        }

    def get_metric_category(self, columns: List[str]) -> Optional[str]:
        """
        Determines whether resolved metrics are analytics, boolean, or mixed.

        Args:
            columns (List[str]): Resolved metric columns.

        Returns:
            Optional[str]:
                - "analytics"
                - "boolean"
                - "mixed"
                - None (if no columns)
        """

        if not columns:
            return None

        in_analytics = any(
            c.lower() in {k.lower() for k in self.column_aliases_analytics}
            for c in columns
        )

        in_boolean = any(
            c.lower() in {k.lower() for k in self.column_aliases_boolean}
            for c in columns
        )

        if in_analytics and in_boolean:
            return "mixed"

        if in_boolean:
            return "boolean"

        if in_analytics:
            return "analytics"

        return None

    def extract_times(self) -> List[str]:
        """
        Extracts explicit times mentioned in the query.

        Returns:
            List[str]: Normalized times in HH:MM:SS format.
        """

        times = set()
        q = self.q.lower()
        for m in re.findall(r"\bat\s+(\d{1,2}(?::\d{2})?\s*[ap]m?)", q):
            nt = normalize_time(m)
            if nt:
                times.add(nt)
        if not times:
            for m in re.findall(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", q):
                nt = normalize_time(m)
                if nt:
                    times.add(nt)
        return sorted(times)

    def extract_weekdays(self) -> List[str]:
        """
        Extracts weekdays mentioned in the query.

        Returns:
            List[str]: Day names (e.g., ["Monday", "Sunday"])
        """

        found = set()
        tokens = re.findall(r"\b[a-z]{3,10}\b", self.q)

        INDEX_TO_DAY_NAME = {
            0: "Sunday",
            1: "Monday",
            2: "Tuesday",
            3: "Wednesday",
            4: "Thursday",
            5: "Friday",
            6: "Saturday"
        }

        for token in tokens:
            for k, aliases in WEEKDAYS.items():
                if token in aliases:
                    day_name = INDEX_TO_DAY_NAME[WEEKDAY_INDEX[k]]
                    found.add(day_name)

        return sorted(found)

    def get_most_recent_weekday(self, day_name: str) -> date:
        """Get the most recent occurrence of a given weekday (not including today).

        Args:
            day_name: Day name like "Sunday", "Monday", etc.

        Returns:
            date: The most recent occurrence of that weekday
        """
        DAY_NAME_TO_INDEX = {
            "Sunday": 6,
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5
        }

        target_weekday = DAY_NAME_TO_INDEX[day_name]
        today = self.now.date()
        current_weekday = today.weekday()

        days_back = (current_weekday - target_weekday) % 7
        if days_back == 0:
            days_back = 7

        return today - timedelta(days=days_back)

    def get_last_n_occurrences_of_weekday(self, day_name: str, n: int) -> Tuple[date, date]:
        """Get date range covering the last N occurrences of a specific weekday.

        Args:
            day_name: Day name like "Sunday", "Monday", etc.
            n: Number of occurrences to include

        Returns:
            Tuple[date, date]: (start_date, end_date) covering all N occurrences
        """
        most_recent = self.get_most_recent_weekday(day_name)

        start_date = most_recent - timedelta(weeks=n-1)

        return start_date, most_recent

    def extract_metrics(self) -> List[str]:
        """
        Extracts metrics mentioned in the query.

        Returns:
             List[str]: Candidate metric column names.
        """
        out = set()
        for col, aliases in self.all_column_aliases.items():
            for a in aliases:
                if re.search(rf"\b{re.escape(a.lower())}\b", self.q):
                    out.add(col)

        return list(out)

    def extract_aggs(self) -> List[str]:
        """
        Extracts metrics mentioned in the query.

        Returns:
             List[str]: Canonical aggregation names (avg, sum)
        """
        out = set()
        for canon, aliases in AGG_SYNONYMS.items():
            for a in aliases:
                if re.search(rf"\b{re.escape(a)}\b", self.q):
                    out.add(canon)
        return list(out)

    def extract_boolean_condition(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Extracts boolean feedback condition after removing metric aliases.

        Returns:
            Tuple[Optional[str], Optional[str]]:
                (canonical_condition, matched_text)
        """

        clean_q = self.q

        for col, aliases in self.all_column_aliases.items():
            for a in aliases:
                clean_q = re.sub(rf"\b{re.escape(a)}\b", "", clean_q)

        matches = []
        for canon, aliases in BOOLEAN_FEEDBACK_TYPES.items():
            for a in aliases:
                if re.search(rf"\b{re.escape(a)}\b", clean_q):
                    matches.append((canon, a))

        if not matches:
            return None, None

        matches.sort(key=lambda x: len(x[1]), reverse=True)

        return matches[0]

    def extract_boolean_condition_clarification_needed(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Extracts boolean condition without stripping metric aliases.
        Used during clarification flows.
        """
        clean_q = self.q

        time_indicators = r"(?:hours?|time|hrs|minutes?|mins|seconds?|secs|duration)"

        matches = []
        for canon, aliases in BOOLEAN_FEEDBACK_TYPES.items():
            for a in aliases:
                pattern = rf"\b{re.escape(a)}\b(?!\s+{time_indicators})"
                if re.search(pattern, clean_q, re.IGNORECASE):
                    matches.append((canon, a))

        if not matches:
            return None, None

        matches.sort(key=lambda x: len(x[1]), reverse=True)
        return matches[0]

    def _column_matches_feedback(self,column: str,feedback_type: str) -> bool:
        """
        Checks whether a column belongs to a given feedback type.

        Args:
            column (str): Column name.
            feedback_type (str): One of run / trip / bypass.

        Returns:
            bool: True if column matches feedback type.
        """
        keywords = BOOLEAN_FEEDBACK_TYPES.get(feedback_type, [])

        col_upper = column.upper()

        for kw in keywords:
            if kw.upper() in col_upper:
                return True

        aliases = self.column_aliases_boolean.get(column.upper(), [])
        for alias in aliases:
            for kw in keywords:
                if kw.lower() in alias.lower():
                    return True

        return False

    def extract_time_range(self) -> Optional[Dict[str, str]]:
        """
        Extracts time range or single start-time / end-time patterns from the query.

        Supports formats:
        - "between 2pm to 9pm"   → {start, end}
        - "from 2pm to 9pm"      → {start, end}
        - "2pm to 9pm"           → {start, end}
        - "14:00 to 21:00"       → {start, end}
        - "from 9am"  (no end)   → {start, start_only: True}
        - "till/until 9am"       → {end, end_only: True}
        - "at 9am"               → handled via extract_times(), NOT here
        """
        query = self.q.lower()

        TIME = r"(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2})"

        range_patterns = [
            rf"between\s+({TIME})\s+(?:to|and)\s+({TIME})",
            rf"from\s+({TIME})\s+to\s+({TIME})",
            rf"at\s+({TIME})\s+({TIME})",
            rf"({TIME})\s+to\s+({TIME})",
        ]

        for pattern in range_patterns:
            match = re.search(pattern, query)
            if match:
                start_raw = match.group(1).replace(" ", "")
                end_raw   = match.group(2).replace(" ", "")
                start_time = normalize_time(start_raw)
                end_time   = normalize_time(end_raw)
                if start_time and end_time:
                    return {"start": start_time, "end": end_time}

        single_match = re.search(rf"\bfrom\s+({TIME})\b", query)
        if single_match:
            time_raw = single_match.group(1).replace(" ", "")
            start_time = normalize_time(time_raw)
            if start_time:
                return {"start": start_time, "start_only": True}

        till_match = re.search(rf"\b(?:till|until)\s+({TIME})\b", query)
        if till_match:
            time_raw = till_match.group(1).replace(" ", "")
            end_time = normalize_time(time_raw)
            if end_time:
                return {"end": end_time, "end_only": True}

        return None

    def apply_single_time(self, base: datetime, t: str) -> Tuple[str, str]:
        """
        Applies a single explicit time to a base date.

        Returns:
            Tuple[str, str]: Identical start and end timestamps.
        """
        h, m, s = map(int, t.split(":"))
        dt = base.replace(hour=h, minute=m, second=s, microsecond=0)
        return fmt_full(dt), fmt_full(dt)

    def extract_date_range(self) -> Tuple[Optional[str], Optional[str], List[str], List[str], Optional[Dict]]:
        """
        Extracts date range, weekdays, and times from the query.

        For time range queries (e.g., "between 2pm to 9pm"), the time range is returned
        in the times list as a dict: {"start": "14:00:00", "end": "21:00:00"}

        Returns:
            Tuple containing:
            - start datetime (str or None)
            - end datetime (str or None)
            - weekdays (List[int])
            - times (List[str] or Dict) - single times as strings, ranges as dict
            - reserved metadata (None)
        """

        query = self.q.lower().strip()
        query = re.sub(r'[?!.,]', '', query)

        time_window = self.extract_time_range()

        if time_window:
            query = re.sub(r"between\s+\d{1,2}(?::\d{2})?\s*[ap]m?\s+(?:to|and)\s+\d{1,2}(?::\d{2})?\s*[ap]m?", "", query)
            query = re.sub(r"from\s+\d{1,2}(?::\d{2})?\s*[ap]m?\s+to\s+\d{1,2}(?::\d{2})?\s*[ap]m?", "", query)
            query = re.sub(r"\d{1,2}(?::\d{2})?\s*[ap]m?\s+to\s+\d{1,2}(?::\d{2})?\s*[ap]m?", "", query)
            if time_window.get("start_only"):
                query = re.sub(r"\bfrom\s+\d{1,2}(?::\d{2})?\s*[ap]m?\b", "", query)
            if time_window.get("end_only"):
                query = re.sub(r"\b(?:till|until)\s+\d{1,2}(?::\d{2})?\s*[ap]m?\b", "", query)
            query = re.sub(r"\s+", " ", query).strip()

        def replace_with_digit(match):
            try:
                return str(w2n.word_to_num(match.group(0)))
            except ValueError:
                return match.group(0)

        number_words_pattern = (
            r'\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
            r'thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|'
            r'thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)\b'
            r'(?:\s+(?:and\s+)?\b(?:one|two|three|four|five|six|seven|eight|nine|ten|'
            r'eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|'
            r'nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|'
            r'hundred|thousand)\b)*'
        )
        query = re.sub(number_words_pattern, replace_with_digit, query)

        query = re.sub(r'\b(a|an)\b\s+(hour|day|week|month)', r'1 \2', query)

        days = self.extract_weekdays()
        times = self.extract_times()
        now = self.now

        last_n_weekdays_match = re.search(r'\blast\s+(\d+)\s+(\w+days?)\b', query)
        if last_n_weekdays_match:
            n = int(last_n_weekdays_match.group(1))
            weekday_str = last_n_weekdays_match.group(2).rstrip('s')

            for day_key, aliases in WEEKDAYS.items():
                if weekday_str in aliases:
                    INDEX_TO_DAY_NAME = {
                        0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
                        4: "Thursday", 5: "Friday", 6: "Saturday"
                    }
                    day_name = INDEX_TO_DAY_NAME[WEEKDAY_INDEX[day_key]]

                    start_date, end_date = self.get_last_n_occurrences_of_weekday(day_name, n)

                    sdt = datetime(start_date.year, start_date.month, start_date.day,
                                   0, 0, 0, tzinfo=now.tzinfo)
                    edt = datetime(end_date.year, end_date.month, end_date.day,
                                   23, 59, 59, tzinfo=now.tzinfo)
                    sdt, edt = _apply_time_window_to_range(sdt, edt)
                    return fmt_full(sdt), fmt_full(edt), [day_name], time_window if time_window else times, None

        def _apply_time_window_to_range(sdt: datetime, edt: datetime) -> Tuple[datetime, datetime]:
            """
            Mutate sdt / edt according to whatever time qualifier was found.

            Rules:
              time_window start_only  → pin sdt to start time only
              time_window end_only    → pin edt to end time only
              time_window start+end   → full intra-day filter; no date boundary change
              single "at" time, single-day  → point query: pin both sdt and edt to that time
              single "at" time, multi-day   → keep day boundaries unchanged; "at" time is
                                              carried in the `time` field for per-day lookup
              no time qualifier       → return unchanged
            """
            if time_window:
                if time_window.get("start_only"):
                    h, mi, s = map(int, time_window["start"].split(":"))
                    sdt = sdt.replace(hour=h, minute=mi, second=s)
                elif time_window.get("end_only"):
                    h, mi, s = map(int, time_window["end"].split(":"))
                    edt = edt.replace(hour=h, minute=mi, second=s)
            elif times and len(times) == 1:
                is_multi_day = sdt.date() != edt.date()
                if not is_multi_day:
                    h, mi, s = map(int, times[0].split(":"))
                    sdt = sdt.replace(hour=h, minute=mi, second=s)
                    edt = edt.replace(hour=h, minute=mi, second=s)
            return sdt, edt

        MONTH_NAMES = {
            "january": 1, "february": 2, "march": 3, "april": 4,
            "may": 5, "june": 6, "july": 7, "august": 8,
            "september": 9, "october": 10, "november": 11, "december": 12,
            "jan": 1, "feb": 2, "mar": 3, "apr": 4,
            "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
        }
        found_month = None
        for month_name, month_num in MONTH_NAMES.items():
            if re.search(rf"\b{month_name}\b", query):
                found_month = month_num
                break

        _from_in_query = bool(re.search(r"\bfrom\b", query))
        _from_is_time_only = (
            _from_in_query
            and bool(time_window and time_window.get("start_only"))
            and not bool(re.search(
                r"\bfrom\s+(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|"
                r"jul|aug|sep|oct|nov|dec)|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|"
                r"oct|nov|dec)\s+\d{1,2})",
                query
            ))
        )

        has_from_to = bool(
            (_from_in_query and not _from_is_time_only)
            or re.search(
                r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|"
                r"sep|oct|nov|dec)\w*\s+to\b", query
            )
            or re.search(
                r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+"
                r"\d{1,2}(?:st|nd|rd|th)?\s+to\b", query
            )
        )
        print("has_from_to:", has_from_to)
        has_explicit_range = any(k in query for k in [
            "last week", "this week", "last month", "this month",
            "last", "past", "between", "from", "to",
            "yesterday", "today", "now"
        ]) or found_month is not None

        _MONTH_WORD_MAP = {
            "jan": "January", "feb": "February", "mar": "March", "apr": "April",
            "may": "May", "jun": "June", "jul": "July", "aug": "August",
            "sep": "September", "oct": "October", "nov": "November", "dec": "December",
            "january": "January", "february": "February", "march": "March",
            "april": "April", "june": "June", "july": "July", "august": "August",
            "september": "September", "october": "October", "november": "November",
            "december": "December",
        }

        def _parse_date_token(s: str, year: int):
            """Parse a date token like 'jan 1st', '20th jan', 'jan 20' into a date."""
            s = s.strip().lower()
            s = re.sub(r"(\d+)(?:st|nd|rd|th)", r"\1", s)
            parts = s.split()
            if len(parts) == 2:
                if parts[0].isdigit():
                    day_s, month_word = parts[0], parts[1]
                else:
                    month_word, day_s = parts[0], parts[1]
                if day_s.isdigit():
                    month_full = _MONTH_WORD_MAP.get(month_word)
                    if month_full:
                        try:
                            from datetime import date as _date
                            return datetime.strptime(
                                f"{int(day_s)} {month_full} {year}", "%d %B %Y"
                            ).date()
                        except ValueError:
                            pass
            return None

        _MONTH_PAT = (
            r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may"
            r"|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?"
            r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        )
        _DATE_TOKEN = (
            rf"(?:{_MONTH_PAT}\s+\d{{1,2}}(?:st|nd|rd|th)?"
            rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_PAT})"
        )

        if days and has_from_to:
            _year = now.year
            print("here im check here")
            def _apply_single_t(sdt, edt):
                return _apply_time_window_to_range(sdt, edt)

            m_range = re.search(
                rf"\bfrom\s+({_DATE_TOKEN})\s+to\s+({_DATE_TOKEN})\b",
                query
            )
            if m_range:
                sd = _parse_date_token(m_range.group(1), _year)
                ed = _parse_date_token(m_range.group(2), _year)
                if sd and ed:
                    sdt = datetime(sd.year, sd.month, sd.day, 0, 0, 0, tzinfo=now.tzinfo)
                    edt = datetime(ed.year, ed.month, ed.day, 23, 59, 59, tzinfo=now.tzinfo)
                    sdt, edt = _apply_single_t(sdt, edt)
                    return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

            m_range2 = re.search(
                rf"\b({_DATE_TOKEN})\s+to\s+({_DATE_TOKEN})\b",
                query
            )
            if m_range2:
                sd = _parse_date_token(m_range2.group(1), _year)
                ed = _parse_date_token(m_range2.group(2), _year)
                if sd and ed:
                    sdt = datetime(sd.year, sd.month, sd.day, 0, 0, 0, tzinfo=now.tzinfo)
                    edt = datetime(ed.year, ed.month, ed.day, 23, 59, 59, tzinfo=now.tzinfo)
                    sdt, edt = _apply_single_t(sdt, edt)
                    return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

            m_from = re.search(rf"\bfrom\s+({_DATE_TOKEN})\b", query)
            if m_from:
                sd = _parse_date_token(m_from.group(1), _year)
                if sd:
                    sdt = datetime(sd.year, sd.month, sd.day, 0, 0, 0, tzinfo=now.tzinfo)
                    edt = now
                    sdt, edt = _apply_single_t(sdt, edt)
                    return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

            query_no_days = query
            for day_list in WEEKDAYS.values():
                for alias in day_list:
                    query_no_days = re.sub(rf"\b{re.escape(alias)}\b", "", query_no_days)
            query_no_days = re.sub(r"\b(every|on|and)\b", "", query_no_days)
            query_no_days = re.sub(r"\s+", " ", query_no_days).strip()
            try:
                r = DateTimeRecognizer(Culture.English).get_datetime_model().parse(query_no_days)
                if r and r[0].resolution:
                    v = r[0].resolution["values"][0]
                    start_val = v.get("start") or v.get("value")
                    if start_val:
                        base_dt = datetime.strptime(start_val[:10], DATE_FMT).replace(tzinfo=now.tzinfo)
                        sdt = base_dt.replace(hour=0, minute=0, second=0)
                        end_val = v.get("end") or start_val
                        edt = datetime.strptime(end_val[:10], DATE_FMT).replace(
                            hour=23, minute=59, second=59, tzinfo=now.tzinfo
                        )
                        sdt, edt = _apply_time_window_to_range(sdt, edt)
                        return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None
            except Exception:
                pass

        if days and found_month and not has_from_to:
            print("it comes here")
            year = now.year
            if found_month > now.month:
                year -= 1
            last_day = monthrange(year, found_month)[1]
            sdt = datetime(year, found_month, 1, 0, 0, 0, tzinfo=now.tzinfo)
            edt = datetime(year, found_month, last_day, 23, 59, 59, tzinfo=now.tzinfo)
            sdt, edt = _apply_time_window_to_range(sdt, edt)
            return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        if days and not has_explicit_range:

            if len(days) == 1:
                recent_date = self.get_most_recent_weekday(days[0])
                sdt = datetime(recent_date.year, recent_date.month, recent_date.day,
                               0, 0, 0, tzinfo=IST)
                edt = datetime(recent_date.year, recent_date.month, recent_date.day,
                               23, 59, 59, tzinfo=IST)
            else:
                recent_dates = [self.get_most_recent_weekday(day) for day in days]
                start_date = min(recent_dates)
                end_date   = max(recent_dates)
                sdt = datetime(start_date.year, start_date.month, start_date.day,
                               0, 0, 0, tzinfo=IST)
                edt = datetime(end_date.year, end_date.month, end_date.day,
                               23, 59, 59, tzinfo=IST)

            sdt, edt = _apply_time_window_to_range(sdt, edt)
            return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        if any(k in query for k in ["now", "right now", "current"]):
            return "", fmt_full(now), days, time_window if time_window else times, None

        m_hrs = re.search(r"\b(?:last|past)\s+(\d+)\s*hours?\b", query)
        m_hr_singular = re.search(r"\b(?:last|past)\s+hours?\b", query)

        if m_hrs or m_hr_singular:
            count = int(m_hrs.group(1)) if m_hrs else 1
            start = now - timedelta(hours=count)
            return fmt_full(start), fmt_full(now), days, time_window if time_window else times, None

        m_duration = re.search(r"\b(?:last|past)\s+(\d+)\s*(day|week|month)s?\b", query)
        if m_duration:
            count = int(m_duration.group(1))
            unit = m_duration.group(2)

            end = now.replace(hour=23, minute=59, second=59, microsecond=0) - timedelta(days=1)

            if unit == "day":
                start = end - timedelta(days=count - 1)

            elif unit == "week":
                start = end - timedelta(weeks=count) + timedelta(days=1)

            elif unit == "month":
                year, month = end.year, end.month - count + 1
                while month <= 0:
                    month += 12
                    year -= 1

                target_day = min(end.day, monthrange(year, month)[1])
                start = datetime(year, month, target_day, tzinfo=now.tzinfo)

            start = start.replace(hour=0, minute=0, second=0, microsecond=0)
            start, end = _apply_time_window_to_range(start, end)
            return fmt_full(start), fmt_full(end), days, time_window if time_window else times, None

        if "today" in query:
            base = now.replace(hour=0, minute=0, second=0, microsecond=0)
            if len(times) == 1 and not time_window:
                s, e = self.apply_single_time(base, times[0])
                return s, e, days, times, None
            sdt, edt = _apply_time_window_to_range(base, now)
            return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        if "yesterday" in query:
            d = now - timedelta(days=1)
            base = d.replace(hour=0, minute=0, second=0, microsecond=0)
            if len(times) == 1 and not time_window:
                s, e = self.apply_single_time(base, times[0])
                return s, e, days, times, None
            end = base.replace(hour=23, minute=59, second=59)
            sdt, edt = _apply_time_window_to_range(base, end)
            return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        this_sun = get_week_sunday(now)
        if "this week" in query:
            start = datetime(this_sun.year, this_sun.month, this_sun.day,
                             0, 0, 0, tzinfo=now.tzinfo)
            start, end_now = _apply_time_window_to_range(start, now)
            return fmt_full(start), fmt_full(end_now), days, time_window if time_window else times, None

        if "last week" in query:
            start = datetime(this_sun.year, this_sun.month, this_sun.day,
                             0, 0, 0, tzinfo=now.tzinfo) - timedelta(days=7)
            end   = (start + timedelta(days=6)).replace(hour=23, minute=59, second=59)
            start, end = _apply_time_window_to_range(start, end)
            return fmt_full(start), fmt_full(end), days, time_window if time_window else times, None

        if "this month" in query:
            start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            start, end_now = _apply_time_window_to_range(start, now)
            return fmt_full(start), fmt_full(end_now), days, time_window if time_window else times, None

        if "last month" in query:
            year, month = now.year, now.month - 1
            if month == 0:
                month = 12
                year -= 1
            last_day = monthrange(year, month)[1]
            start = datetime(year, month, 1, 0, 0, 0, tzinfo=now.tzinfo)
            end = datetime(year, month, last_day, 23, 59, 59, tzinfo=now.tzinfo)
            start, end = _apply_time_window_to_range(start, end)
            return fmt_full(start), fmt_full(end), days, time_window if time_window else times, None

        if "so far" in query:

            now = self.now

            if re.search(r"\bso\s+far\s+this\s+year\b", query):
                start = now.replace(
                    month=1, day=1,
                    hour=0, minute=0, second=0, microsecond=0
                )
                start, end_now = _apply_time_window_to_range(start, now)
                return fmt_full(start), fmt_full(end_now), days, time_window if time_window else times, None

            if re.search(r"\bso\s+far\s+this\s+month\b", query):
                start = now.replace(
                    day=1,
                    hour=0, minute=0, second=0, microsecond=0
                )
                start, end_now = _apply_time_window_to_range(start, now)
                return fmt_full(start), fmt_full(end_now), days, time_window if time_window else times, None

            if re.search(r"\bso\s+far\s+this\s+week\b", query):
                this_sun = get_week_sunday(now)
                start = datetime(
                    this_sun.year, this_sun.month, this_sun.day,
                    0, 0, 0, tzinfo=now.tzinfo
                )
                start, end_now = _apply_time_window_to_range(start, now)
                return fmt_full(start), fmt_full(end_now), days, time_window if time_window else times, None
            _sf_date_match = re.search(
                rf"\bfrom\s+({_DATE_TOKEN})\b", query
            )
            if _sf_date_match:
                _sf_sd = _parse_date_token(_sf_date_match.group(1), now.year)
                if _sf_sd:
                    _sf_sdt = datetime(_sf_sd.year, _sf_sd.month, _sf_sd.day,
                                       0, 0, 0, tzinfo=now.tzinfo)
                    _sf_sdt, _sf_edt = _apply_time_window_to_range(_sf_sdt, now)
                    return fmt_full(_sf_sdt), fmt_full(_sf_edt), days, time_window if time_window else times, None

            if re.search(r"\bso\s+far(\s+today)?\b", query):
                start = now.replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
                return fmt_full(start), fmt_full(now), days, time_window if time_window else times, None

        _SPECIFIC_DATE_PAT = (
            r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
            r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?"
            r"|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
            r"|"
            r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?"
            r"|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+"
            r"(\d{1,2})(?:st|nd|rd|th)?\b"
        )
        print("checking specific date pattern")
        if not re.search(r"\bto\b", query) and not re.search(r"\bfrom\b", query):

            _sm = re.search(_SPECIFIC_DATE_PAT, query, re.IGNORECASE)
            if _sm:
                if _sm.group(1):
                    _day, _mon = int(_sm.group(1)), _sm.group(2)
                else:
                    _mon, _day = _sm.group(3), int(_sm.group(4))
                _MONTH_ABBR = {
                    "jan":"January","feb":"February","mar":"March","apr":"April",
                    "may":"May","jun":"June","jul":"July","aug":"August",
                    "sep":"September","oct":"October","nov":"November","dec":"December",
                }
                _mon_full = _MONTH_ABBR.get(_mon[:3].lower())
                if _mon_full:
                    try:
                        _sd = datetime.strptime(f"{_day} {_mon_full} {now.year}", "%d %B %Y").date()
                        _sdt = datetime(_sd.year, _sd.month, _sd.day, 0, 0, 0, tzinfo=now.tzinfo)
                        _edt = datetime(_sd.year, _sd.month, _sd.day, 23, 59, 59, tzinfo=now.tzinfo)
                        _sdt, _edt = _apply_time_window_to_range(_sdt, _edt)
                        return fmt_full(_sdt), fmt_full(_edt), days, time_window if time_window else times, None
                    except ValueError:
                        pass

        if found_month and not has_from_to:
            print("checking month-only pattern")

            _year_match = re.search(r"\b(20\d{2})\b", query)
            if _year_match:
                _year = int(_year_match.group(1))
            else:
                _year = now.year
                if found_month > now.month:
                    _year -= 1

            _last_day = monthrange(_year, found_month)[1]
            _sdt = datetime(_year, found_month, 1, 0, 0, 0, tzinfo=now.tzinfo)

            _is_current_month = (_year == now.year and found_month == now.month)
            if _is_current_month:
                _edt = now
            else:
                _edt = datetime(_year, found_month, _last_day, 23, 59, 59, tzinfo=now.tzinfo)

            _sdt, _edt = _apply_time_window_to_range(_sdt, _edt)
            return fmt_full(_sdt), fmt_full(_edt), days, time_window if time_window else times, None

        _year = now.year

        m_range = re.search(
            rf"\bfrom\s+({_DATE_TOKEN})\s+to\s+({_DATE_TOKEN})\b", query
        )
        if m_range:
            sd = _parse_date_token(m_range.group(1), _year)
            ed = _parse_date_token(m_range.group(2), _year)
            if sd and ed:
                sdt = datetime(sd.year, sd.month, sd.day,  0,  0,  0, tzinfo=now.tzinfo)
                edt = datetime(ed.year, ed.month, ed.day, 23, 59, 59, tzinfo=now.tzinfo)
                sdt, edt = _apply_time_window_to_range(sdt, edt)
                return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        m_range2 = re.search(
            rf"\b({_DATE_TOKEN})\s+to\s+({_DATE_TOKEN})\b", query
        )
        if m_range2:
            sd = _parse_date_token(m_range2.group(1), _year)
            ed = _parse_date_token(m_range2.group(2), _year)
            if sd and ed:
                sdt = datetime(sd.year, sd.month, sd.day,  0,  0,  0, tzinfo=now.tzinfo)
                edt = datetime(ed.year, ed.month, ed.day, 23, 59, 59, tzinfo=now.tzinfo)
                sdt, edt = _apply_time_window_to_range(sdt, edt)
                return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        m_from_only = re.search(rf"\bfrom\s+({_DATE_TOKEN})\b", query)
        if m_from_only:
            sd = _parse_date_token(m_from_only.group(1), _year)
            if sd:
                sdt = datetime(sd.year, sd.month, sd.day, 0, 0, 0, tzinfo=now.tzinfo)
                edt = now
                sdt, edt = _apply_time_window_to_range(sdt, edt)
                return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        if _from_in_query and found_month:
            _year_match = re.search(r"\b(20\d{2})\b", query)
            _from_year = int(_year_match.group(1)) if _year_match else now.year
            if not _year_match and found_month > now.month:
                _from_year -= 1
            sdt = datetime(_from_year, found_month, 1, 0, 0, 0, tzinfo=now.tzinfo)
            edt = now
            sdt, edt = _apply_time_window_to_range(sdt, edt)
            return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None

        if time_window and time_window.get("start_only"):
            print("checking specific date 111111111111")
            base = now.replace(hour=0, minute=0, second=0, microsecond=0)
            h, mi, s = map(int, time_window["start"].split(":"))
            start_t = base.replace(hour=h, minute=mi, second=s)
            return fmt_full(start_t), fmt_full(now), days, time_window, None
        if times and len(times) == 1 and not time_window:
            base = now.replace(hour=0, minute=0, second=0, microsecond=0)
            s, e = self.apply_single_time(base, times[0])
            return s, e, days, times, None

        try:
            r = DateTimeRecognizer(Culture.English).get_datetime_model().parse(query)
            if r and r[0].resolution:
                v = r[0].resolution["values"][0]
                start_val = v.get("start") or v.get("value")
                if start_val:
                    base_dt = datetime.strptime(start_val[:10], DATE_FMT).replace(tzinfo=now.tzinfo)
                    if len(times) == 1 and not time_window:
                        s, e = self.apply_single_time(base_dt, times[0])
                        return s, e, days, times, None
                    sdt = base_dt.replace(hour=0, minute=0, second=0)
                    end_val = v.get("end") or start_val
                    edt = datetime.strptime(end_val[:10], DATE_FMT).replace(hour=23, minute=59, second=59, tzinfo=now.tzinfo)
                    sdt, edt = _apply_time_window_to_range(sdt, edt)
                    return fmt_full(sdt), fmt_full(edt), days, time_window if time_window else times, None
        except Exception:
            pass

        return None, None, days, time_window if time_window else times, None

    def extract_process_trigger(self, q: str) -> bool:
        """
        Detects if the query is asking about the currently running process in the SBR cycle.

        Args:
            q (str): The input query string.

        Returns:
            bool: True if the query matches, False otherwise.
        """
        if not q or not isinstance(q, str):
            return False

        normalized = q.strip()
        normalized = re.sub(r'\s+', ' ', normalized)

        pattern = re.compile(
            r'\b(what|which)\s+'
            r'process(es)?\s+'
            r'(is|are)\s+'
            r'(currently\s+)?'
            r'(running|active|executing|happening)\s+'
            r'(in\s+)?'
            r'(the\s+)?'
            r's\.?\s?b\.?\s?r\.?'
            r'\s+cycle'
            r'\s*\??',
            re.IGNORECASE
        )

        return bool(pattern.search(normalized))

    def parse(self) -> Dict[str, Any]:
        """
        Parses the query into a final structured intent object.

        Returns:
            Dict[str, Any]: Fully resolved query intent.
        """

        selected_column = self.context.get("selected_column")

        if selected_column:
            selected_column = [item.lower() for item in selected_column]

            metric_resolution = {
                "status": "confirmed",
                "columns": selected_column,
                "source": "explicit_selection"
            }
        else:

            resolver = ColumnResolver(self.query,self.all_column_aliases,self.column_aliases_analytics,self.column_aliases_boolean)

            condition,condition_text = self.extract_boolean_condition_clarification_needed()
            metric_resolution = resolver.resolve(condition)

        metric_cols = metric_resolution.get("columns", [] )
        cumulative_info = self.get_cumulative_info(metric_cols)
        metric_category = self.get_metric_category(metric_cols)

        condition = None
        condition_text = None

        condition, condition_text = self.extract_boolean_condition()

        if metric_resolution["status"] == "clarification_needed" and metric_resolution["intent"] != "analytics" :
            options_list = metric_resolution["options"]

            condition,condition_text = self.extract_boolean_condition_clarification_needed()

            if condition == "run":
                allowed_columns = self.column_aliases_boolean_feedback
            elif condition == "trip":
                allowed_columns = self.column_aliases_boolean_trip
            elif condition == "bypass":
                allowed_columns = self.column_aliases_boolean_bypass
            else:
                allowed_columns = set()

            allowed_columns = {str(c).lower() for c in allowed_columns}

            metric_resolution["options"] = [
                opt for opt in options_list
                if str(opt.get("column", "")).lower() in allowed_columns
            ]

        elif metric_resolution["status"] == "clarification_needed" and metric_resolution["intent"] == "analytics":

            metric_resolution["options"] = sorted((
                opt for opt in metric_resolution.get("options", [])
                if opt.get("intent") == "analytics"
             ),
            key=lambda x: (x.get("label", "").lower(), x.get("column", "").lower()))

        if metric_category == "analytics":

            if condition:
                return {
                    "error": "Boolean state (feedback / trip / bypass  etc.) cannot be applied to analytics metrics",
                    "metric_resolution": metric_resolution,
                    "suggestions": self.generate_boolean_state_suggestions(
                        self.query,
                        metric_resolution.get("columns", []),
                        mode="remove_state",
                        condition_text=condition_text
                    )

            }

            intent = "analytics"

        elif metric_category == "boolean":
            if not condition:
                return {
                    "error": "Boolean metric requires a state (run / trip / bypass etc.)",
                     "metric_resolution": metric_resolution,
                     "suggestions": self.generate_boolean_state_suggestions(
                        self.query,
                        metric_resolution.get("columns", []),
                        mode="add_state"
                    )
                }

            intent = "boolean"

        elif metric_category == "mixed":
            return {
                "error": "Cannot mix analytics and boolean metrics in one query",
                "metric_resolution": metric_resolution
            }

        else:
            intent = ""

        clean_query = self.query

        if metric_resolution.get("status") == "confirmed":
            clean_query = remove_column_text_from_query(
                self.query,
                metric_resolution.get("columns", []),
                self.all_column_aliases
            )

        original_q = self.q
        self.q = clean_query.lower()

        aggregation = self.extract_aggs()
        date_from, date_to, day, time, _ = self.extract_date_range()

        count_and_list = self.extract_count_and_list_intent()
        threshold = self.extract_threshold_condition()

        self.q = original_q

        _from_date_only = date_from[:10] if date_from else None
        _to_date_only   = date_to[:10]   if date_to   else None
        _is_multi_day_at = (
            isinstance(time, list)
            and len(time) == 1
            and _from_date_only
            and _to_date_only
            and _from_date_only != _to_date_only
        )

        if _is_multi_day_at:
            date_range_out: Dict[str, Any] = {
                "from": date_from,
                "to": date_to,
                "day": day,
                "time_range": {"start": time[0], "end": time[0]},
            }
        else:
            date_range_out = {
                "from": date_from,
                "to": date_to,
                "day": day,
                "time": time,
            }

        return {
            "intent": intent,
            "metric_resolution": metric_resolution,
            "aggregation": aggregation,
            "condition": condition,
            "condition_text": condition_text,
            "is_cumulative": cumulative_info,
            "count_and_list": count_and_list,
            "threshold": threshold,
            "date_range": date_range_out,
        }

    def generate_boolean_state_suggestions(self,text: str,resolved_columns: List[str],mode: str = "add_state",condition_text: Optional[str] = None) -> List[str]:
        """
        Generates query suggestions for boolean-related errors.

        Args:
            text (str): Original user query.
            resolved_columns (List[str]): Resolved metric column names.
            mode (str):
                - "add_state"   → boolean metric missing a state (run/trip/bypass)
                                Appends valid state aliases to the query.
                - "remove_state" → analytics metric has an invalid boolean condition
                                Strips the detected condition text from the query.
            condition_text (Optional[str]): The matched boolean alias to remove.
                                            Only used when mode="remove_state".

        Returns:
            List[str]: List of suggested corrected queries.
        """
        base_text = text.strip().rstrip("?")

        if mode == "remove_state":
            if condition_text:
                cleaned = re.sub(
                    rf"\b{re.escape(condition_text)}\b",
                    "",
                    base_text,
                    flags=re.IGNORECASE
                )
                cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip("?")
                return [f"{cleaned}?"]
            return [f"{base_text}?"]

        suggestions = []
        feedback_types_found = set()

        for col in resolved_columns:
            for fb_type in BOOLEAN_FEEDBACK_TYPES.keys():
                if self._column_matches_feedback(col, fb_type):
                    feedback_types_found.add(fb_type)

        if not feedback_types_found:
            feedback_types_found = {"run", "trip", "bypass"}

        for fb_type in feedback_types_found:
            for alias in BOOLEAN_FEEDBACK_TYPES.get(fb_type, []):
                suggestions.append(f"{base_text} {alias}?")

        return suggestions

def parse_query(query: str, plant_id, context: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Public API wrapper for parsing user queries.

    Args:
        query (str): Raw user query.
        plant_id: Plant identifier.
        context (Optional[Dict]): Conversational context.

    Returns:
        Dict[str, Any]: Parsed query intent.
    """
    return QueryParser(query, plant_id, context).parse()
