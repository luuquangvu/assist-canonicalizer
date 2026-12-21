"""Tests for routing recognized intents and resolving fallback agents."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.components.conversation.const import HOME_ASSISTANT_AGENT

from custom_components.assist_canonicalizer.const import DOMAIN, ConfigKey, IntentRoutingMode
from custom_components.assist_canonicalizer.intent_routing import (
    is_valid_routing_fallback,
    resolve_entry_intent_routing_policy,
)
from tests.ha_test_harness import MockConfigEntry


def test_routing_defaults_to_disabled() -> None:
    """Leave legacy entries and requests without an entry unchanged."""
    for entry in (None, MockConfigEntry(domain=DOMAIN)):
        policy = resolve_entry_intent_routing_policy(entry)
        assert not policy.enabled
        assert not policy.allow_exact_match
        assert not policy.should_bypass("HassTurnOn", exact_match=False)


@pytest.mark.parametrize(
    ("mode", "listed", "unlisted"),
    [
        (IntentRoutingMode.DISABLED, False, False),
        (IntentRoutingMode.BLACKLIST, True, False),
        (IntentRoutingMode.WHITELIST, False, True),
    ],
)
@pytest.mark.parametrize("allow_exact", [False, True])
def test_intent_membership_and_exact_match_exception(
    mode: IntentRoutingMode, listed: bool, unlisted: bool, allow_exact: bool
) -> None:
    """Apply the optional exception only to exact matches in either routing mode."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            ConfigKey.INTENT_ROUTING_MODE: mode.value,
            ConfigKey.INTENT_ROUTING_LIST: ["HassTurnOn", "CustomIntent"],
            ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH: allow_exact,
        },
    )
    policy = resolve_entry_intent_routing_policy(entry)
    assert policy.enabled is (mode != IntentRoutingMode.DISABLED)
    cases = (("CustomIntent", listed), ("HassTurnOn", listed), ("HassTurnOff", unlisted))
    for name, bypass in cases:
        assert policy.should_bypass(name, exact_match=False) is bypass
        assert policy.should_bypass(name, exact_match=True) is (bypass and not allow_exact)


def test_routing_options_override_individual_entry_values() -> None:
    """Preserve the configured mode while replacing the list and disabling the exception."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            ConfigKey.INTENT_ROUTING_MODE: "blacklist",
            ConfigKey.INTENT_ROUTING_LIST: ["HassTurnOff"],
            ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH: True,
        },
        options={
            ConfigKey.INTENT_ROUTING_LIST: ["CustomIntent"],
            ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH: False,
        },
    )
    policy = resolve_entry_intent_routing_policy(entry)
    assert not policy.allow_exact_match
    assert policy.should_bypass("CustomIntent", exact_match=True)
    assert not policy.should_bypass("HassTurnOff", exact_match=False)


@pytest.mark.parametrize("agent_id", [None, " ", HOME_ASSISTANT_AGENT, "self"])
def test_invalid_routing_targets_skip_lookup(agent_id: str | None) -> None:
    """Reject missing, default and recursive targets before querying the registry."""
    entry = MockConfigEntry(domain=DOMAIN, entry_id="self")
    with patch("custom_components.assist_canonicalizer.intent_routing.async_get_agent") as lookup:
        assert not is_valid_routing_fallback(MagicMock(), entry, agent_id)
        lookup.assert_not_called()


@pytest.mark.parametrize(
    "agent",
    [
        None,
        SimpleNamespace(available=False),
        SimpleNamespace(entity_id=HOME_ASSISTANT_AGENT),
        SimpleNamespace(unique_id="self-conversation"),
        SimpleNamespace(registry_entry=SimpleNamespace(config_entry_id="self")),
    ],
)
def test_ineligible_routing_agents(agent: object) -> None:
    """Reject missing or unavailable agents and alternate IDs for excluded agents."""
    entry = MockConfigEntry(domain=DOMAIN, entry_id="self")
    agents = {"conversation.alias": agent, HOME_ASSISTANT_AGENT: object()}
    with patch(
        "custom_components.assist_canonicalizer.intent_routing.async_get_agent",
        side_effect=lambda hass, agent_id: agents[agent_id],
    ):
        assert not is_valid_routing_fallback(MagicMock(), entry, "conversation.alias")


def test_routing_agent_lookup_failure() -> None:
    """Treat a failed lookup during setup as an unavailable fallback."""
    with patch(
        "custom_components.assist_canonicalizer.intent_routing.async_get_agent",
        side_effect=KeyError,
    ):
        assert not is_valid_routing_fallback(MagicMock(), None, "missing")


def test_default_agent_with_a_different_entity_id_is_rejected() -> None:
    """Reject the default agent by identity even after an entity ID collision."""
    default = SimpleNamespace(entity_id="conversation.home_assistant_2")
    with patch(
        "custom_components.assist_canonicalizer.intent_routing.async_get_agent",
        return_value=default,
    ):
        assert not is_valid_routing_fallback(MagicMock(), None, default.entity_id)
