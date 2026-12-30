"""Graph schema and conservative alias normalization."""
import csv
import logging
import unicodedata
from typing import Literal
from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger(__name__)
Label = Literal['Concept', 'Transform', 'Property', 'System', 'Formula']
Relation = Literal['DEPENDS_ON', 'SPECIAL_CASE_OF', 'HAS_PROPERTY', 'DETERMINES', 'CONTRASTS_WITH']


def _clean(name):
    return ' '.join(unicodedata.normalize('NFKC', name).split())


def load_alias_map(path):
    aliases = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            canonical = _clean(row['canonical'])
            for name in [canonical, *row['aliases'].split('|')]:
                if _clean(name):
                    aliases[_clean(name).casefold()] = canonical
    return aliases


def normalize_entity(name, alias_map):
    name = _clean(name)
    return alias_map.get(name.casefold(), name)


class Entity(BaseModel):
    name: str = Field(min_length=1)
    label: Label


class Triple(BaseModel):
    head: Entity
    relation: Relation
    tail: Entity
    source: str = ''
    section: str = ''
    chunk_id: str = ''


def filter_valid_triples(raw_triples, alias_map):
    valid = []
    rejected = 0
    for raw in raw_triples:
        try:
            triple = Triple.model_validate(raw)
            head = normalize_entity(triple.head.name, alias_map)
            tail = normalize_entity(triple.tail.name, alias_map)
            if not head or not tail or head.casefold() == tail.casefold():
                raise ValueError('empty entity or self-loop')
            triple.head.name, triple.tail.name = head, tail
            valid.append(triple)
        except (ValidationError, ValueError, TypeError, AttributeError):
            rejected += 1
    log.warning('Filtered %d invalid triple(s) out of %d', rejected, len(raw_triples))
    return valid
