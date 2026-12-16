HEADER = "Retrieved public notes for this task. An empty body means nothing was delivered."
FOLLOW_CAP = 24
TRIGGER_CAP = 8
CASE_CAP = 6
TEXT_CAP = 3600
CASE_CHARS = 900
FLAT_RELATIVE = 0.8
CHARS_PER_TOKEN = 4.0
LEARNING_RATE = 0.5
FLAT_LOW_CAP = 1800
PRICE_INPUT = 0.27
PRICE_OUTPUT = 1.10
WITHHELD_FAMILIES = frozenset()

def text_cap(arm: str) -> int:
    return FLAT_LOW_CAP if arm == "DYNAMIC_FLAT_1800" else TEXT_CAP
