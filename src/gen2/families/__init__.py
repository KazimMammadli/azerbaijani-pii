"""Registry of all 12 core PII families plus the PII-free distractor family."""
from __future__ import annotations

from ..template import Template
from . import banking, contracts, forms, official, pii_free, test_independent

CORE_FAMILIES: tuple[str, ...] = (
    "employment_contract",
    "loan_agreement",
    "account_statement",
    "payment_order",
    "invoice",
    "power_of_attorney",
    "application",
    "reference_letter",
    "hr_order",
    "rental_agreement",
    "insurance_policy",
    "filled_form",
)

FAMILIES: tuple[str, ...] = CORE_FAMILIES + ("pii_free",)

_ALL_TEMPLATES: list[Template] = [
    *contracts.TEMPLATES,
    *banking.TEMPLATES,
    *official.TEMPLATES,
    *forms.TEMPLATES,
    *pii_free.TEMPLATES,
    *test_independent.TEMPLATES,
]

_BY_FAMILY_SPLIT: dict[tuple[str, str], list[Template]] = {}
for _t in _ALL_TEMPLATES:
    _BY_FAMILY_SPLIT.setdefault((_t.family, _t.split), []).append(_t)


def get_templates(family: str, split: str) -> list[Template]:
    """Return all templates registered for `(family, split)`."""
    return list(_BY_FAMILY_SPLIT.get((family, split), ()))


def all_templates(split: str | None = None) -> list[Template]:
    """Return all registered templates, optionally filtered by `split`."""
    if split is None:
        return list(_ALL_TEMPLATES)
    return [t for t in _ALL_TEMPLATES if t.split == split]
