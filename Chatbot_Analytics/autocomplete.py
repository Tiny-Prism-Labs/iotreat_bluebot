
"""
Production-Ready Smart Autocomplete Module
Handles all edge cases:
 - ? or . at end = question complete, no suggestions
 - Date already in input = no suggestions
 - "last" at end = suggest 3 days, 7 days, week, month...
 - "this" at end = suggest week, month
 - "what" or "what is" alone = general suggestions
 - "is" at start = pump/blower status suggestions
"""

import re
from typing import List, Dict, Optional
from Chatbot_Analytics.autocomplete_config_smart import get_config

class SmartAutocomplete:

    def __init__(self, custom_config: Optional[Dict] = None):
        self.config = custom_config or get_config()

    def _is_question_complete(self, text: str) -> bool:
        """
        Returns True if the sentence ends with ? or .
        meaning the user has completed the question
        """
        return text.strip().endswith('?') or text.strip().endswith('.')

    def _extract_words(self, text: str) -> List[str]:
        """Extract lowercase words, removing all punctuation"""
        if not text:
            return []
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        return [w for w in text.split() if w]

    def _has_date_already(self, words: List[str]) -> bool:
        """
        Returns True if a complete date phrase is already in the input.
        Checks for:
          - Full phrases like "last 7 days", "this week", "last month"
          - Standalone words like "today", "yesterday"
        """
        text = ' '.join(words)

        for suggestion in self.config['date_suggestions']:
            if suggestion.lower() in text:
                return True

        standalone = {'today', 'yesterday'}
        return any(w in standalone for w in words)

    def _get_date_continuations(self, words: List[str]) -> List[str]:
        """
        If user typed "last" or "this" as last word,
        suggest time period continuations.
        Only triggers if a date is NOT already complete.
        """
        if self._has_date_already(words):
            return []

        last_word = words[-1] if words else ''

        if last_word == 'last':
            return ['3 days', '5 days', '6 days', '7 days', 'week', 'month', '30 days', '90 days']
        elif last_word == 'this':
            return ['week', 'month']

        return []

    def _check_date_trigger(self, words: List[str]) -> bool:
        """
        Returns True if a complete word pair exists in text
        AND no date has been provided yet.
        """
        if self._has_date_already(words):
            return False

        for trigger in self.config['date_triggers']:
            if all(w in words for w in trigger):
                return True

        return False

    def _already_has_suggestion(self, words: List[str], suggestion: str) -> bool:
        """Returns True if all words of a suggestion are already in input"""
        return all(w in words for w in suggestion.split())

    def _get_word_suggestions(self, words: List[str], last_word: str) -> List[str]:
        """
        Returns word pair suggestions.
        Skips if:
          - A complete date phrase is already present
          - The suggestion words are already in the input
        """
        if self._has_date_already(words):
            return []

        if last_word and last_word in self.config['word_pairs']:
            return [
                s for s in self.config['word_pairs'][last_word]
                if not self._already_has_suggestion(words, s)
            ]

        for word in words:
            if word in self.config['word_pairs']:
                missing = [
                    s for s in self.config['word_pairs'][word]
                    if not self._already_has_suggestion(words, s)
                ]
                if missing:
                    return missing

        return []

    def _get_general_suggestions(self, words: List[str]) -> List[str]:
        """
        When user types only generic words like "what" or "what is",
        return helpful example suggestions to guide them.
        """
        generic_only = {'what', 'is', 'how',
                        'show', 'get', 'give', 'tell', 'check'}

        if all(w in generic_only for w in words):
            first = words[0] if words else ''

            if first == 'is':
                return [
                    'pump running feedback today',
                    'pump trip today',
                    'blower running feedback today',
                    'blower trip today',
                ]
            else:
                return [
                    'power consumption last week',
                    'treated water today',
                    'total runtime last 7 days',
                    'energy consumption this month',
                    'sbr tank level yesterday',
                ]

        return []

    def _get_last_significant_word(self, words: List[str]) -> str:
        """Returns last non-filler word (keeps 'last' and 'this' as they matter)"""
        filler = {
            'is', 'the', 'what', 'how', 'when', 'where', 'why',
            'a', 'an', 'in', 'on', 'at', 'to', 'for',
            'show', 'me', 'get', 'give', 'tell', 'check'
        }
        for w in reversed(words):
            if w not in filler:
                return w
        return ''

    def get_suggestions(self, text: str) -> Dict:
        """
        Main function. Pass any text, get back suggestions.

        Returns:
            {"status": "success", "data": [...]}
            {"status": "failure", "data": "no suggestions"}
        """
        failure = {"status": "failure", "data": "no suggestions"}

        if not text or not text.strip():
            return failure

        if self._is_question_complete(text):
            return failure

        words = self._extract_words(text)
        if not words:
            return failure

        last_word = self._get_last_significant_word(words)

        continuations = self._get_date_continuations(words)
        if continuations:
            return {"status": "success", "data": continuations}

        if self._check_date_trigger(words):
            return {"status": "success", "data": self.config['date_suggestions'].copy()}

        word_suggestions = self._get_word_suggestions(words, last_word)
        if word_suggestions:
            return {"status": "success", "data": word_suggestions}

        general = self._get_general_suggestions(words)
        if general:
            return {"status": "success", "data": general}

        return failure

    def reload_config(self):
        self.config = get_config()

_instance = None

def get_suggestions(text: str, config: Optional[Dict] = None) -> Dict:
    """
    Production entry point.

    Args:
        text: Input text from user
        config: Optional custom config (uses autocomplete_config_smart.py by default)

    Returns:
        {"status": "success", "data": [...list of suggestions...]}
        {"status": "failure", "data": "no suggestions"}
    """
    global _instance
    if _instance is None:
        _instance = SmartAutocomplete(config)
    return _instance.get_suggestions(text)

def reload_config():
    global _instance
    if _instance:
        _instance.reload_config()