"""Verify live intent routing against the installed Home Assistant grammar."""

from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import device_registry, intent
from homeassistant.setup import async_setup_component

from custom_components.assist_canonicalizer.const import DATA_RUNTIME, DOMAIN, ConfigKey
from tests.ha_test_harness import MockConfigEntry


@pytest.mark.current_intents
async def test_media_routing_on_options_save(hass: HomeAssistant) -> None:
    """Route a real German wildcard match without invoking the media handler."""
    from homeassistant.components.media_player.intent import MediaSearchAndPlayHandler

    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, conversation.DOMAIN, {})
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    runtime = hass.data[DOMAIN][entry.entry_id][DATA_RUNTIME]

    fallback = MockConfigEntry(domain="test_fallback", title="Test fallback", data={})
    fallback.add_to_hass(hass)
    agent = AsyncMock(spec=conversation.AbstractConversationAgent)
    agent.async_process.return_value = conversation.ConversationResult(
        response=intent.IntentResponse(language="de")
    )
    conversation.async_set_agent(hass, fallback, agent)
    device = device_registry.async_get(hass).async_get_or_create(
        config_entry_id=fallback.entry_id,
        identifiers={("test_fallback", "satellite")},
        suggested_area="Wohnzimmer",
    )
    handler = MediaSearchAndPlayHandler()
    intent.async_register(hass, handler)
    options = hass.config_entries.options
    form = await options.async_init(entry.entry_id)
    saved = await options.async_configure(
        form["flow_id"],
        {
            ConfigKey.FALLBACK_AGENT_ID: fallback.entry_id,
            ConfigKey.INTENT_ROUTING_MODE: "blacklist",
            ConfigKey.INTENT_ROUTING_LIST: [handler.intent_type],
            ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH: False,
        },
    )
    assert saved.get("type") is FlowResultType.CREATE_ENTRY
    text = "Spiele Weihnachtsmusik"
    context = Context()
    with patch.object(handler, "async_handle") as play:
        await conversation.async_converse(
            hass, text, None, context, language="de", agent_id=entry.entry_id, device_id=device.id
        )
    play.assert_not_called()
    agent.async_process.assert_awaited_once()
    received = agent.async_process.call_args.args[0]
    assert received.text == text
    assert received.context is context
    assert received.device_id == device.id
    assert received.language == "de"
    assert hass.data[DOMAIN][entry.entry_id][DATA_RUNTIME] is runtime
    assert runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"
    conversation.async_unset_agent(hass, fallback)
    assert await hass.config_entries.async_unload(entry.entry_id)
