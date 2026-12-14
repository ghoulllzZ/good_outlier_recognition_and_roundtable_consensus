"""Shared identifiers for the four Likert dimensions."""

DIMENSIONS = ["Understandable", "Unambiguous", "Correctness", "Verifiable"]
DIM_SHORT = {
    "Understandable": "U",
    "Unambiguous": "A",
    "Correctness": "C",
    "Verifiable": "V",
}
SHORT_DIM = {v: k for k, v in DIM_SHORT.items()}
INPUT_DIM_ALIASES = {
    **DIM_SHORT,
    "可理解性": "U",
    "无歧义": "A",
    "正确性": "C",
    "可验证性": "V",
}
