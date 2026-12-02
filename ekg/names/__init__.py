"""The names a document contains, kept apart from its notes: titles, headers, reference lists
and passing mentions that carry no fact, which notes alone would lose."""

from .models import NAMES_RULES, VERSION, NameMention, Relationship, valid_names

__all__ = ["NAMES_RULES", "VERSION", "NameMention", "Relationship", "valid_names"]
