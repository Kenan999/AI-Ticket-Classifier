"""Persistent, classification-only priority of individual registered LLM models.

The live settings UI shows only connected models. Stored identifiers are safe
catalog keys; credentials, model responses and tickets never enter this file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from backend.llms.local_catalog import selected, selection_options


def default_order():
    """Default: selected local model, other locals, then configured cloud choices."""
    models = selection_options()
    selected_local = 'local:' + selected()['id']
    local = [model for model in models if model['provider'] == 'local']
    cloud = [model for model in models if model['provider'] != 'local']
    ranked = (sorted(local, key=lambda item: item['id'] != selected_local) +
              sorted(cloud, key=lambda item: (item['provider'] != 'openai',
                                              ':' in item['id'])))
    return [{'provider': model['provider'], 'model_id': model['id']}
            for model in ranked]


def validate_order(order, *, connected_ids=None):
    """Accept a unique subset of registered *models*, not just three providers.

    When saving from the UI, require every and only currently connected model.
    This also prevents client-submitted keys or unregistered model identifiers.
    """
    options = {item['id']: item for item in selection_options()}
    if not isinstance(order, list) or not 1 <= len(order) <= len(options):
        raise ValueError('Supply one or more registered classification models')
    normalized = []
    seen = set()
    for choice in order:
        if not isinstance(choice, dict) or set(choice) != {'provider', 'model_id'}:
            raise ValueError('Each slot must contain only provider and model_id')
        provider, model_id = choice['provider'], choice['model_id']
        if not isinstance(provider, str) or not isinstance(model_id, str):
            raise ValueError('Invalid model selection')
        model = options.get(model_id)
        if model is None or model['provider'] != provider or model_id in seen:
            raise ValueError('Unknown or duplicate classification model')
        seen.add(model_id)
        normalized.append({'provider': provider, 'model_id': model_id})
    if connected_ids is not None and seen != set(connected_ids):
        raise ValueError('Priority must contain every currently connected model exactly once; refresh model status')
    return normalized


def get_order(path):
    """Read saved ranking and append newly discovered registered models.

    Old three-provider settings remain a valid prefix. Connected status is
    applied separately so offline models never appear in the priority slots.
    """
    defaults = default_order()
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(value, dict) or set(value) != {'order'}:
            raise ValueError('Invalid priority file')
        saved = validate_order(value['order'])
        used = {choice['model_id'] for choice in saved}
        return saved + [entry for entry in defaults if entry['model_id'] not in used], True
    except (OSError, ValueError, TypeError, KeyError):
        return defaults, False


def save_order(path, order, *, connected_ids=None):
    normalized = validate_order(order, connected_ids=connected_ids)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile('w', encoding='utf-8', dir=dest.parent,
                                prefix='.classification-priority-', delete=False) as file:
            tmp = Path(file.name)
            os.chmod(tmp, 0o600)
            json.dump({'order': normalized}, file, separators=(',', ':'))
            file.write('\n')
        os.replace(tmp, dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return normalized
