# """
# Smart Autocomplete Configuration
# Auto-generates date triggers from word pairs - No manual duplication needed!
# """

# # =============================================================================
# # WORD PAIRS CONFIGURATION
# # Define what words trigger what suggestions
# # =============================================================================

# WORD_PAIRS = {
#     # Power & Energy
#     'power': ['consumption'],
#     'electricity': ['consumption'],
#     'energy': ['consumption'],
    
#     # Water & Sewage
#     'treated': ['water', 'sewage', 'water tank', 'water tank level'],
#     'stp': ['treated water'],
#     'final': ['water', 'tank'],
    
#     # Tanks & Levels
#     'sbr': ['tank', 'tank level', 'cycle'],
#     'aeration': ['tank'],
#     'decant': ['tank', 'tank level'],
#     'filter': ['feed tank'],
#     'level': ['treated water tank lt4 %'],
#     'air': ['blower'],
    
#     # Runtime & Hours
#     'total': ['runtime', 'count'],
#     'running': ['hours', 'time', 'hrs'],
#     'remaining': ['time', 'time for process complete', 'time for re-aeration in minutes'],
    
#     # Cycles & Counts
#     'backwash': ['cycle'],
#     'count': ['of sbr cycle', 'of backwash', 'of pumps'],
    
#     # Measurements
#     'ph': ['treated water op1', 'value', 'treated water'],
#     'turbidity': ['treated water ot1 ntu', 'treated water'],

#     #others
#     "incoming": ['water'],
#     "sewage": ['treated water'],
#     "raw": ['water'],
#     "incoming": ['water'],
#     "feed": ['in progress'],
#     "run": ['feedback'],
#     "trip": ['feedback'],
#     "re-aeration": ['in progress'],
#     "re-settling": ['in progress'],
    
# }

# # =============================================================================
# # DATE SUGGESTIONS CONFIGURATION
# # The actual date/time options to show
# # =============================================================================

# DATE_SUGGESTIONS = [
#     'today',
#     'yesterday',
#     'last 3 days',
#     'last 5 days',
#     'last 7 days',
#     'last week',
#     'last month',
#     'this week',
#     'this month',
# ]

# TIME_SUGGESTIONS = [
#     'at 2 PM',
#     'at 10:15 AM',
#     'at 7 PM'
# ]

# INSTANT_SUGGESTIONS = [
#     'today',
#     'yesterday',
#     'now',
# ]
# # =============================================================================
# # EXCLUSION RULES (Optional)
# # Words that should NOT trigger date suggestions even if they form pairs
# # =============================================================================

# EXCLUDE_FROM_DATE_TRIGGERS = {
#     # Add word pairs that should NOT show dates
#     # Format: ('word1', 'word2')
#     # Example: ('filter', 'feed') - if you don't want dates for "filter feed"
# }

# # =============================================================================
# # CUSTOM DATE TRIGGERS (Optional)
# # Only needed for special cases not covered by auto-generation
# # =============================================================================

# MANUAL_DATE_TRIGGERS = [
#     # Add here ONLY if you need special triggers not in word_pairs
#     # Most of the time, this should be EMPTY!
#     # Example: ('special', 'case', 'three', 'words')
# ]

# # =============================================================================
# # AUTO-GENERATION LOGIC
# # Automatically creates date triggers from word pairs
# # =============================================================================

# def _generate_date_triggers_from_word_pairs():
#     """
#     Automatically generate date triggers from word pairs.
#     Any complete word pair becomes a date trigger.
    
#     Logic:
#     - If 'power': ['consumption'] exists
#     - Then ('power', 'consumption') becomes a date trigger
#     - Handles multi-word suggestions too!
#     """
#     auto_triggers = []
    
#     for trigger_word, suggestions in WORD_PAIRS.items():
#         for suggestion in suggestions:
#             # Split multi-word suggestions
#             suggestion_words = suggestion.split()
            
#             # Create trigger tuple
#             if len(suggestion_words) == 1:
#                 # Single word: ('power', 'consumption')
#                 trigger = (trigger_word, suggestion_words[0])
#             else:
#                 # Multi-word: ('treated', 'water', 'tank', 'level')
#                 trigger = (trigger_word,) + tuple(suggestion_words)
            
#             # Check if it's not excluded
#             if trigger not in EXCLUDE_FROM_DATE_TRIGGERS:
#                 auto_triggers.append(trigger)
    
#     return auto_triggers


# def get_date_triggers():
#     """
#     Get all date triggers (auto-generated + manual)
    
#     Returns:
#         List of date trigger tuples
#     """
#     # Auto-generate from word pairs
#     auto_triggers = _generate_date_triggers_from_word_pairs()
    
#     # Combine with manual triggers
#     all_triggers = auto_triggers + MANUAL_DATE_TRIGGERS
    
#     # Remove duplicates while preserving order
#     seen = set()
#     unique_triggers = []
#     for trigger in all_triggers:
#         if trigger not in seen:
#             seen.add(trigger)
#             unique_triggers.append(trigger)
    
#     return unique_triggers


# # =============================================================================
# # MAIN CONFIG FUNCTION
# # =============================================================================

# def get_config():
#     """
#     Returns the complete configuration dictionary with auto-generated triggers
#     """
#     return {
#         'word_pairs': WORD_PAIRS,
#         'date_triggers': get_date_triggers(),  # Auto-generated!
#         'date_suggestions': DATE_SUGGESTIONS
#     }

"""
Smart Autocomplete Configuration
Auto-generates date triggers from word pairs - No manual duplication needed!
"""

# =============================================================================
# WORD PAIRS CONFIGURATION
# Define what words trigger what suggestions
# =============================================================================

WORD_PAIRS = {
    # Power & Energy
    'power': ['consumption'],
    'electricity': ['consumption'],
    'energy': ['consumption'],
    
    # Water & Sewage
    'treated': ['water', 'sewage', 'water tank', 'water tank level'],
    'stp': ['treated water'],
    'final': ['water', 'tank'],
    
    # Tanks & Levels
    'sbr': ['tank', 'tank level', 'cycle'],
    'aeration': ['tank'],
    'decant': ['tank', 'tank level'],
    'filter': ['feed tank'],
    'level': ['treated water tank lt4 %'],
    'air': ['blower'],
    
    # Runtime & Hours
    'total': ['runtime', 'count'],
    'running': ['hours', 'time', 'hrs'],
    'remaining': ['time', 'time for process complete', 'time for re-aeration in minutes'],
    
    # Cycles & Counts
    'backwash': ['cycle'],
    'count': ['of sbr cycle', 'of backwash', 'of pumps'],
    
    # Measurements
    'ph': ['treated water op1', 'value', 'treated water'],
    'turbidity': ['treated water ot1 ntu', 'treated water'],

    #others
    "incoming": ['water'],
    "sewage": ['treated water'],
    "raw": ['water'],
    "incoming": ['water'],
    "feed": ['in progress'],
    "run": ['feedback'],
    "trip": ['feedback'],
    "re-aeration": ['in progress'],
    "re-settling": ['in progress'],
    
}


# =============================================================================
# DATE SUGGESTIONS CONFIGURATION
# The actual date/time options to show
# =============================================================================

DATE_SUGGESTIONS = [
    'today',
    'yesterday',
    'last 3 days',
    'last 5 days',
    'last 6 days',
    'last 7 days',
    'last week',
    'last month',
    'this week',
    'this month',
    'last 30 days',
    'last 90 days',
]

TIME_SUGGESTIONS = [
    'at 2 PM',
    'at 10:15 AM',
    'at 7 PM'
]

INSTANT_SUGGESTIONS = [
    'today',
    'yesterday',
    'now',
]

# =============================================================================
# EXCLUSION RULES (Optional)
# Words that should NOT trigger date suggestions even if they form pairs
# =============================================================================

EXCLUDE_FROM_DATE_TRIGGERS = {
    # Add word pairs that should NOT show dates
    # Format: ('word1', 'word2')
    # Example: ('filter', 'feed') - if you don't want dates for "filter feed"
}

# =============================================================================
# CUSTOM DATE TRIGGERS (Optional)
# Only needed for special cases not covered by auto-generation
# =============================================================================

MANUAL_DATE_TRIGGERS = [
    # Add here ONLY if you need special triggers not in word_pairs
    # Most of the time, this should be EMPTY!
    # Example: ('special', 'case', 'three', 'words')
]

# =============================================================================
# AUTO-GENERATION LOGIC
# Automatically creates date triggers from word pairs
# =============================================================================

def _generate_date_triggers_from_word_pairs():
    """
    Automatically generate date triggers from word pairs.
    Any complete word pair becomes a date trigger.
    
    Logic:
    - If 'power': ['consumption'] exists
    - Then ('power', 'consumption') becomes a date trigger
    - Handles multi-word suggestions too!
    """
    auto_triggers = []
    
    for trigger_word, suggestions in WORD_PAIRS.items():
        for suggestion in suggestions:
            # Split multi-word suggestions
            suggestion_words = suggestion.split()
            
            # Create trigger tuple
            if len(suggestion_words) == 1:
                # Single word: ('power', 'consumption')
                trigger = (trigger_word, suggestion_words[0])
            else:
                # Multi-word: ('treated', 'water', 'tank', 'level')
                trigger = (trigger_word,) + tuple(suggestion_words)
            
            # Check if it's not excluded
            if trigger not in EXCLUDE_FROM_DATE_TRIGGERS:
                auto_triggers.append(trigger)
    
    return auto_triggers


def get_date_triggers():
    """
    Get all date triggers (auto-generated + manual)
    
    Returns:
        List of date trigger tuples
    """
    # Auto-generate from word pairs
    auto_triggers = _generate_date_triggers_from_word_pairs()
    
    # Combine with manual triggers
    all_triggers = auto_triggers + MANUAL_DATE_TRIGGERS
    
    # Remove duplicates while preserving order
    seen = set()
    unique_triggers = []
    for trigger in all_triggers:
        if trigger not in seen:
            seen.add(trigger)
            unique_triggers.append(trigger)
    
    return unique_triggers


# =============================================================================
# MAIN CONFIG FUNCTION
# =============================================================================

def get_config():
    """
    Returns the complete configuration dictionary with auto-generated triggers
    """
    return {
        'word_pairs': WORD_PAIRS,
        'date_triggers': get_date_triggers(),  # Auto-generated!
        'date_suggestions': DATE_SUGGESTIONS
    }


# # =============================================================================
# # DEBUGGING / INSPECTION FUNCTIONS
# # =============================================================================

# def show_generated_triggers():
#     """
#     Print all auto-generated date triggers for inspection
#     Useful for debugging and verifying your configuration
#     """
#     triggers = get_date_triggers()
    
#     print("=" * 70)
#     print(f"TOTAL DATE TRIGGERS: {len(triggers)}")
#     print("=" * 70)
#     print("\nAuto-generated from word pairs:\n")
    
#     for i, trigger in enumerate(triggers, 1):
#         trigger_str = " → ".join(trigger)
#         print(f"{i:3d}. {trigger_str}")
    
#     print("\n" + "=" * 70)
#     print(f"Total word pairs: {len(WORD_PAIRS)}")
#     print(f"Total date triggers: {len(triggers)}")
#     print("=" * 70)


# def validate_config():
#     """
#     Validate configuration and show any issues
#     """
#     issues = []
    
#     # Check for empty word pairs
#     for word, suggestions in WORD_PAIRS.items():
#         if not suggestions:
#             issues.append(f"Empty suggestions for word: '{word}'")
    
#     # Check for duplicate suggestions
#     for word, suggestions in WORD_PAIRS.items():
#         if len(suggestions) != len(set(suggestions)):
#             issues.append(f"Duplicate suggestions for word: '{word}'")
    
#     if issues:
#         print("\n⚠️  CONFIGURATION ISSUES FOUND:")
#         for issue in issues:
#             print(f"   - {issue}")
#     else:
#         print("\n✅ Configuration is valid!")
    
#     return len(issues) == 0


# # =============================================================================
# # TESTING
# # =============================================================================

# if __name__ == '__main__':
#     print("🔍 AUTOCOMPLETE CONFIGURATION ANALYSIS\n")
    
#     # Show generated triggers
#     show_generated_triggers()
    
#     # Validate configuration
#     validate_config()
    
#     # Show sample config
#     print("\n" + "=" * 70)
#     print("SAMPLE CONFIGURATION OUTPUT:")
#     print("=" * 70)
#     config = get_config()
#     print(f"\nWord pairs: {len(config['word_pairs'])} entries")
#     print(f"Date triggers: {len(config['date_triggers'])} triggers (auto-generated!)")
#     print(f"Date suggestions: {len(config['date_suggestions'])} options")
    
#     print("\n✅ Configuration ready for use!")
#     print("   Just edit WORD_PAIRS - date triggers auto-generate!")