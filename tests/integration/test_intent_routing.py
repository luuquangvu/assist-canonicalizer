"""Verify live intent routing against the installed Home Assistant grammar."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from aiohttp.resolver import ThreadedResolver
from homeassistant.components import assist_pipeline, conversation
from homeassistant.components.conversation.const import DATA_COMPONENT, HOME_ASSISTANT_AGENT
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import device_registry, intent
from homeassistant.setup import async_setup_component

from custom_components.assist_canonicalizer.const import DATA_RUNTIME, DOMAIN, ConfigKey
from tests.ha_test_harness import HARNESS_MODULE, MockConfigEntry

if TYPE_CHECKING:
    from pytest_homeassistant.typing import MockHAClientWebSocket, WebSocketGenerator


class RecordingAgent(conversation.ConversationEntity):
    """Record fallback requests through the installed conversation lifecycle."""

    _attr_name = "Recording fallback"

    def __init__(self) -> None:
        """Keep requests and the actual history visible to the agent."""
        self.requests: list[conversation.ConversationInput] = []
        self.histories: list[list[str | None]] = []

    @property
    def supported_languages(self) -> list[str]:
        """Support both test languages."""
        return ["en", "de"]

    async def async_process(
        self, user_input: conversation.ConversationInput
    ) -> conversation.ConversationResult:
        """Use Core's chat log when available."""
        if hasattr(conversation.ConversationEntity, "_async_handle_message"):
            return await super().async_process(user_input)
        return self._reply(user_input)

    async def _async_handle_message(
        self, user_input: conversation.ConversationInput, chat_log: conversation.ChatLog
    ) -> conversation.ConversationResult:
        """Respond in the same log as the calling agent."""
        self.histories.append(
            [
                item.content
                for item in chat_log.content
                if isinstance(item, conversation.UserContent | conversation.AssistantContent)
            ]
        )
        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(agent_id=self.entity_id, content="Fallback reply")
        )
        return self._reply(user_input)

    def _reply(self, user_input: conversation.ConversationInput) -> conversation.ConversationResult:
        """Return a successful response without calling a service."""
        self.requests.append(user_input)
        response = intent.IntentResponse(language=user_input.language)
        response.async_set_speech("Fallback reply")
        return conversation.ConversationResult(
            response=response, conversation_id=user_input.conversation_id
        )


@pytest.fixture
async def fallback(hass: HomeAssistant) -> AsyncGenerator[RecordingAgent]:
    """Register a real conversation entity, addressable by its entity ID."""
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, conversation.DOMAIN, {})
    agent = RecordingAgent()
    component = hass.data[DATA_COMPONENT]
    await component.async_add_entities([agent])
    try:
        yield agent
    finally:
        await component.async_remove_entity(agent.entity_id)


async def _pipeline_client(
    hass: HomeAssistant, hass_ws_client: WebSocketGenerator
) -> MockHAClientWebSocket:
    """Keep the loopback test client from starting pycares' persistent shutdown thread."""
    with patch("aiohttp.connector.DefaultResolver", ThreadedResolver):
        return await hass_ws_client(hass)


async def _pipeline_turn(
    client: MockHAClientWebSocket,
    text: str,
    *,
    conversation_id: str | None = None,
    processed_locally: bool = False,
) -> str:
    """Run Core's intent stage through the same WebSocket command as Assist."""
    await client.send_json_auto_id(
        {
            "type": "assist_pipeline/run",
            "start_stage": "intent",
            "end_stage": "intent",
            "input": {"text": text},
            "conversation_id": conversation_id,
        }
    )
    result = await client.receive_json()
    assert result["success"], result
    speech = None
    while True:
        message = await client.receive_json()
        assert message["id"] == result["id"]
        event = message["event"]
        assert event["type"] != "error", event
        if event["type"] == "intent-end":
            assert speech is None
            data = event["data"]
            assert data["processed_locally"] is processed_locally
            speech = data["intent_output"]["response"]["speech"]["plain"]["speech"]
        if event["type"] == "run-end":
            assert isinstance(speech, str)
            return speech


@pytest.mark.compatibility
@pytest.mark.parametrize("prefer_local", [False, True])
async def test_pipeline_fallback_history(
    hass: HomeAssistant,
    fallback: RecordingAgent,
    hass_ws_client: WebSocketGenerator,
    prefer_local: bool,
) -> None:
    """A rejected local turn must not leak into the fallback conversation."""
    assert await async_setup_component(hass, "assist_pipeline", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        options={
            ConfigKey.FALLBACK_AGENT_ID: fallback.entity_id,
            ConfigKey.MIN_CONFIDENCE: 1.0,
            ConfigKey.MIN_MARGIN: 1.0,
        },
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    default = conversation.agent_manager.async_get_agent(hass, HOME_ASSISTANT_AGENT)
    assert default is not None
    await assist_pipeline.async_update_pipeline(
        hass,
        assist_pipeline.async_get_pipeline(hass),
        conversation_engine=entry.entry_id,
        prefer_local_intents=prefer_local,
    )
    client = await _pipeline_client(hass, hass_ws_client)
    texts = ["zzqv first request", "zzqv second request"]
    with (
        patch.object(
            conversation, "async_handle_intents", wraps=conversation.async_handle_intents
        ) as core_local,
        patch.object(default, "async_process", wraps=default.async_process) as shortcut,
    ):
        for text in texts:
            speech = await _pipeline_turn(client, text, conversation_id="fallback-history")
            assert speech == "Fallback reply"
            assert core_local.await_count == int(prefer_local)
            assert shortcut.await_count == int(not prefer_local)
            core_local.reset_mock()
            shortcut.reset_mock()
    assert [request.text for request in fallback.requests] == texts
    if hasattr(conversation.ConversationEntity, "_async_handle_message"):
        assert fallback.histories == [[texts[0]], [texts[0], "Fallback reply", texts[1]]]
    assert await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.compatibility
async def test_turn_on_routing(
    hass: HomeAssistant, fallback: RecordingAgent, hass_ws_client: WebSocketGenerator
) -> None:
    """Run the same recognized command before and after activating the blacklist."""
    assert await async_setup_component(hass, "assist_pipeline", {})
    light = "light.desk"
    hass.states.async_set(light, "off", {"friendly_name": "Desk Lamp"})
    async_expose_entity(hass, conversation.DOMAIN, light, True)
    calls = HARNESS_MODULE.async_mock_service(hass, "light", "turn_on")
    intent.async_register(hass, intent.ServiceIntentHandler("HassTurnOn", "light", "turn_on"))
    entry = MockConfigEntry(
        domain=DOMAIN, options={ConfigKey.FALLBACK_AGENT_ID: fallback.entity_id}
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    text = "turn on Desk Lamp"
    await assist_pipeline.async_update_pipeline(
        hass,
        assist_pipeline.async_get_pipeline(hass),
        conversation_engine=entry.entry_id,
        prefer_local_intents=False,
    )
    client = await _pipeline_client(hass, hass_ws_client)
    await _pipeline_turn(client, text)
    await hass.async_block_till_done()
    assert len(calls) == 1
    assert calls[0].data["entity_id"] == light
    assert not fallback.requests
    hass.config_entries.async_update_entry(
        entry,
        options={
            **entry.options,
            ConfigKey.INTENT_ROUTING_MODE: "blacklist",
            ConfigKey.INTENT_ROUTING_LIST: ["HassTurnOn"],
            ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH: False,
        },
    )
    await hass.async_block_till_done()
    agent = conversation.agent_manager.async_get_agent(hass, entry.entry_id)
    assert agent is not None
    with patch.object(agent, "async_process", wraps=agent.async_process) as process:
        assert await _pipeline_turn(client, text) == "Fallback reply"
        await hass.async_block_till_done()
        assert len(calls) == 1
        assert len(fallback.requests) == 1
        process.assert_awaited_once()
        assert process.await_args is not None
        assert fallback.requests[0].context is process.await_args.args[0].context
        process.reset_mock()
        # Core can handle a strict match before the agent sees its blacklist.
        await assist_pipeline.async_update_pipeline(
            hass, assist_pipeline.async_get_pipeline(hass), prefer_local_intents=True
        )
        await _pipeline_turn(client, text, processed_locally=True)
        process.assert_not_awaited()
    await hass.async_block_till_done()
    assert len(calls) == 2
    assert calls[1].data["entity_id"] == light
    assert len(fallback.requests) == 1
    assert fallback.requests[0].text == text
    runtime = hass.data[DOMAIN][entry.entry_id][DATA_RUNTIME]
    assert runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"
    assert await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.current_intents
async def test_media_routing_on_options_save(hass: HomeAssistant, fallback: RecordingAgent) -> None:
    """Route a real German wildcard match without invoking the media handler."""
    from homeassistant.components.media_player.intent import MediaSearchAndPlayHandler

    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    runtime = hass.data[DOMAIN][entry.entry_id][DATA_RUNTIME]

    device = device_registry.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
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
            ConfigKey.FALLBACK_AGENT_ID: fallback.entity_id,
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
    assert len(fallback.requests) == 1
    received = fallback.requests[0]
    assert received.text == text
    assert received.context is context
    assert received.device_id == device.id
    assert received.language == "de"
    assert hass.data[DOMAIN][entry.entry_id][DATA_RUNTIME] is runtime
    assert runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"
    assert await hass.config_entries.async_unload(entry.entry_id)
