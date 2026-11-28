"""Cooperative cancellation of new Evaluation jobs.

Stopping does not terminate server processes or clear result files. A currently
in-flight HTTP request may finish before the cancellation checkpoint.
"""


class EvaluationCancelled(Exception):
    """The user requested that this particular evaluation run stop."""
