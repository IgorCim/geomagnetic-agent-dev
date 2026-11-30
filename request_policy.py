"""Explicit user restrictions are authority, independent of a model decision.

The legacy download-ban pattern is reused unchanged. No tool routing, network,
case identifiers or expected test answers exist here.
"""
from __future__ import annotations
import copy
import re
from request_planner import unquoted

DOWNLOAD_BAN_PATTERN = 'не\\s+(?:скачивай|загружай|скачивать|загружать)|без\\s+(?:(?:новой|повторной)\\s+)?(?:загруз|скачивания)|no\\s+refetch'


def forbids_download(query):
    """The existing guard, with the same matching rules as chat_session."""
    return bool(re.search(DOWNLOAD_BAN_PATTERN, query.lower()))


def enforce(intent, query):
    """Return a distinct effective intent; never rewrite the raw model decision."""
    if intent.get('status') != 'ok' or intent.get('download') not in ('allowed', 'forbidden'):
        raise ValueError('accepted intent required')
    operational = unquoted(query).lower()
    match = re.search(DOWNLOAD_BAN_PATTERN, operational)
    model = intent['download']
    effective = 'forbidden' if match or model == 'forbidden' else 'allowed'
    boundary = dict(model_download=model, effective_download=effective, explicit_user_ban=bool(match),
                    model_disagrees=bool(match) and model != effective,
                    rule='existing_explicit_download_ban' if match else 'model_restriction',
                    matched_text=match.group(0) if match else '')
    result = copy.deepcopy(intent)
    result.update(download=effective, reuse_only=effective == 'forbidden')
    return result, boundary


# Existing effect rules, shared without extending their vocabulary.
DERIVATION_BAN_PATTERN = r'без\s+(?:(?:скачивания|загрузки)\s+и\s+)?(?:повторного\s+)?расч[её]та\s+h\s*[/,]\s*d\s*[/,]\s*i|не\s+вызывай\s+calculate_derived_components|calculate_derived_components\s+не\s+вызывай'
SOURCE_SUBSTITUTION_BAN_PATTERN = r'не\s+(?:подменяй|меняй)\s+источник'


def forbids_derivation(text):
    return bool(re.search(DERIVATION_BAN_PATTERN, str(text).lower()))


def forbids_source_substitution(text):
    return bool(re.search(SOURCE_SUBSTITUTION_BAN_PATTERN, str(text).lower()))
