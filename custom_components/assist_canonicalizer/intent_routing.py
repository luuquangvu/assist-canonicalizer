"""Intent routing policy and fallback agent eligibility."""

from __future__ import annotations

from dataclasses import dataclass

from homeassistant.components.conversation.agent_manager import async_get_agent
from homeassistant.components.conversation.const import HOME_ASSISTANT_AGENT
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from .const import ConfigKey, IntentRoutingMode


@dataclass(frozen=True, slots=True)
class IntentRoutingPolicy:
    """Decide which recognized intents should go directly to the fallback."""

    mode: IntentRoutingMode
    intents: frozenset[str]
    allow_exact_match: bool

    @property
    def enabled(self) -> bool:
        """Return whether intent routing is active."""
        return self.mode != IntentRoutingMode.DISABLED

    def should_bypass(self, intent_name: str, *, exact_match: bool) -> bool:
        """Apply the exact-match exception before checking intent membership."""
        if not self.enabled or (exact_match and self.allow_exact_match):
            return False
        if self.mode == IntentRoutingMode.BLACKLIST:
            return intent_name in self.intents
        return intent_name not in self.intents


_DISABLED = IntentRoutingPolicy(IntentRoutingMode.DISABLED, frozenset(), False)


def routing_intents(value: object) -> list[str]:
    """Return stored intent identifiers, preserving case and selection order."""
    if not isinstance(value, (list, tuple)):
        return []
    return [name for name in value if isinstance(name, str) and name.strip()]


def resolve_entry_intent_routing_policy(entry: ConfigEntry | None) -> IntentRoutingPolicy:
    """Resolve each routing option independently, skipping list work when disabled."""
    if entry is None:
        return _DISABLED
    options = entry.options
    data = entry.data
    mode = options.get(ConfigKey.INTENT_ROUTING_MODE, data.get(ConfigKey.INTENT_ROUTING_MODE))
    if mode not in (IntentRoutingMode.BLACKLIST, IntentRoutingMode.WHITELIST):
        return _DISABLED
    names = options.get(ConfigKey.INTENT_ROUTING_LIST, data.get(ConfigKey.INTENT_ROUTING_LIST))
    allow_exact = options.get(
        ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH,
        data.get(ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH, False),
    )
    return IntentRoutingPolicy(
        IntentRoutingMode(mode), frozenset(routing_intents(names)), allow_exact is True
    )


def agent_belongs_to_entry(agent: object, entry_id: str) -> bool:
    """Identify the canonicalizer entity even when its entity ID changes."""
    registry_entry = getattr(agent, "registry_entry", None)
    return getattr(agent, "unique_id", None) == f"{entry_id}-conversation" or (
        registry_entry is not None and getattr(registry_entry, "config_entry_id", None) == entry_id
    )


def is_external_routing_agent(hass: HomeAssistant, agent_id: str, agent: object) -> bool:
    """Require an available agent distinct from the Home Assistant default."""
    return (
        agent_id != HOME_ASSISTANT_AGENT
        and getattr(agent, "entity_id", None) != HOME_ASSISTANT_AGENT
        and bool(getattr(agent, "available", True))
        and agent is not async_get_agent(hass, HOME_ASSISTANT_AGENT)
    )


def is_valid_routing_fallback(
    hass: HomeAssistant, entry: ConfigEntry | None, agent_id: object
) -> bool:
    """Check the routing target against Home Assistant's live agent registry."""
    if not isinstance(agent_id, str) or not agent_id.strip() or agent_id == HOME_ASSISTANT_AGENT:
        return False
    if entry is not None and agent_id == entry.entry_id:
        return False
    try:
        agent = async_get_agent(hass, agent_id)
    except (KeyError, ValueError):
        return False
    if agent is None or (entry is not None and agent_belongs_to_entry(agent, entry.entry_id)):
        return False
    return is_external_routing_agent(hass, agent_id, agent)
