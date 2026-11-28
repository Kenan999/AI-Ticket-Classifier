"""Compatibility adapter. Use backend.core.review and backend.storage.review_feedback."""
from backend.core.review import ReviewError, validate_review
from backend.storage.review_feedback import append_review

def save_review(case, payload, csv_path):
    record, result = validate_review(case, payload)
    append_review(csv_path, record)
    return result
