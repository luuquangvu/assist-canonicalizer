"""Home Assistant registry metadata for candidate generation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import area_registry, entity_registry, floor_registry, intent

from .const import (
    AREA_SLOT_NAMES,
    ASSISTANT_CONVERSATION,
    ENTITY_SLOT_NAMES,
    FLOOR_SLOT_NAMES,
)


def async_registry_slot_values(hass: HomeAssistant) -> dict[str, tuple[str, ...]]:
    """Return candidate slot values from exposed HA metadata."""
    entities_by_domain = _exposed_entity_names_by_domain(hass)
    entities = (name for domain_names in entities_by_domain.values() for name in domain_names)
    areas = _area_names(hass)
    floors = _floor_names(hass)
    return build_registry_slot_values(
        entity_names=entities,
        area_names=areas,
        floor_names=floors,
        entity_names_by_domain=entities_by_domain,
    )


def build_registry_slot_values(
    *,
    entity_names: Iterable[str] = (),
    area_names: Iterable[str] = (),
    floor_names: Iterable[str] = (),
    entity_names_by_domain: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Build slot values from supplied registry metadata."""
    slot_values: dict[str, tuple[str, ...]] = {}
    _assign_slot_values(slot_values, ENTITY_SLOT_NAMES, entity_names)
    for domain, names in (entity_names_by_domain or {}).items():
        if isinstance(domain, str) and domain.strip():
            _assign_slot_values(slot_values, _domain_slot_names(ENTITY_SLOT_NAMES, domain), names)
    _assign_slot_values(slot_values, AREA_SLOT_NAMES, area_names)
    _assign_slot_values(slot_values, FLOOR_SLOT_NAMES, floor_names)
    return slot_values


def merge_slot_values(
    primary: Mapping[str, tuple[str, ...]],
    fallback: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Merge slot values while preserving explicit primary values."""
    merged = dict(fallback)
    for slot_name, values in primary.items():
        merged[slot_name] = values
    return merged


def _assign_slot_values(
    slot_values: dict[str, tuple[str, ...]],
    slot_names: Iterable[str],
    values: Iterable[str],
) -> None:
    """Assign cleaned values to each related slot name."""
    cleaned = tuple(_deduplicate_texts(values))
    if not cleaned:
        return
    for slot_name in slot_names:
        slot_values[slot_name] = cleaned


def _domain_slot_names(slot_names: Iterable[str], domain: str) -> tuple[str, ...]:
    """Return domain-scoped slot names."""
    normalized_domain = domain.strip()
    return tuple(f"{slot_name}:{normalized_domain}" for slot_name in slot_names)


def _exposed_entity_names_by_domain(hass: HomeAssistant) -> dict[str, tuple[str, ...]]:
    """Return names and aliases for entities exposed to Assist grouped by domain."""
    try:
        reg = entity_registry.async_get(hass)
        states = hass.states.async_all()
    except (AttributeError, RuntimeError):
        return {}

    names_by_domain: dict[str, list[str]] = {}
    for state in states:
        entity_id = getattr(state, "entity_id", "")
        if not isinstance(entity_id, str) or "." not in entity_id:
            continue
        try:
            if not async_should_expose(hass, ASSISTANT_CONVERSATION, entity_id):
                continue
        except (KeyError, RuntimeError):
            continue
        domain = entity_id.split(".", 1)[0]
        entry = reg.async_get(entity_id)
        names_by_domain.setdefault(domain, []).extend(_entity_names(hass, entry, state))
    return {domain: tuple(_deduplicate_texts(names)) for domain, names in names_by_domain.items()}


def _entity_names(
    hass: HomeAssistant,
    entry: entity_registry.RegistryEntry | None,
    state: State,
) -> Iterable[str]:
    """Use Assist's spoken names, respecting an explicitly empty alias list."""
    get_aliases = getattr(intent, "async_get_entity_aliases", None)
    if get_aliases is not None:
        yield from get_aliases(hass, entry, state=state)
        return

    # Older Assist versions always include the state name alongside aliases.
    if entry is not None:
        for alias in entry.aliases:
            if isinstance(alias, str) and alias.strip():
                yield alias.strip()
    yield state.name


def _area_names(hass: HomeAssistant) -> tuple[str, ...]:
    """Return area names and aliases."""
    try:
        areas = area_registry.async_get(hass).async_list_areas()
    except (AttributeError, RuntimeError):
        return ()
    return tuple(_deduplicate_texts(_entry_names_and_aliases(areas)))


def _floor_names(hass: HomeAssistant) -> tuple[str, ...]:
    """Return floor names and aliases."""
    try:
        floors = floor_registry.async_get(hass).async_list_floors()
    except (AttributeError, RuntimeError):
        return ()
    return tuple(_deduplicate_texts(_entry_names_and_aliases(floors)))


def _entry_names_and_aliases(
    entries: Iterable[object],
) -> Iterable[str]:
    """Yield spoken names and aliases from area or floor registry entries."""
    for entry in entries:
        name = getattr(entry, "name", None)
        if isinstance(name, str):
            yield name
        aliases = getattr(entry, "aliases", ())
        if isinstance(aliases, Iterable) and not isinstance(aliases, str):
            for alias in aliases:
                if isinstance(alias, str):
                    yield alias


def _deduplicate_texts(values: Iterable[str]) -> Iterable[str]:
    """Yield non-empty text values once, preserving order."""
    seen: set[str] = set()
    for value in values:
        cleaned = " ".join(value.split())
        if not cleaned:
            continue
        normalized = cleaned.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        yield cleaned
