"""Pure decision rules for routing low-confidence tickets to human review."""

DEFAULT = 0.75


def validate_threshold(value):
    """Accept an explicit numeric threshold in the inclusive interval [0, 1]."""
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Threshold must be a number from 0 to 1")
    return float(value)


def requires_human_review(confidence, threshold):
    """Route a model prediction below the threshold to human review."""
    return confidence < threshold
