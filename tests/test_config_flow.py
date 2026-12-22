"""Tests for Assist Canonicalizer config flow helpers."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.components.conversation.const import HOME_ASSISTANT_AGENT
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent
from homeassistant.helpers.selector import BooleanSelector, SelectSelector

import custom_components.assist_canonicalizer.config_flow as config_flow
from custom_components.assist_canonicalizer.config_flow import (
    AssistCanonicalizerConfigFlow,
    AssistCanonicalizerOptionsFlow,
    _available_fallback_agents,
    _config_schema,
)
from custom_components.assist_canonicalizer.ha_compat import vol
from tests.ha_test_harness import MockConfigEntry


def test_available_fallback_agents_includes_conversation_entities(
    monkeypatch: pytest.MonkeyPatch,
    fallback_agent_manager_factory: Any,
) -> None:
    """Include ConversationEntity agent ids alongside config-entry agents."""
    data_component_key = object()
    manager = fallback_agent_manager_factory(
        [SimpleNamespace(id="entry-agent-id", name="Entry Agent")]
    )

    monkeypatch.setattr(config_flow, "get_agent_manager", lambda hass: manager)
    monkeypatch.setattr(config_flow, "DATA_COMPONENT", data_component_key)
    monkeypatch.setattr(config_flow, "HOME_ASSISTANT_AGENT", "conversation.home_assistant")

    hass = SimpleNamespace(
        data={
            data_component_key: SimpleNamespace(
                entities=[
                    SimpleNamespace(
                        entity_id="conversation.openai_conversation",
                        name="OpenAI Conversation",
                    ),
                    SimpleNamespace(
                        entity_id="conversation.assist_canonicalizer",
                        name="Assist Canonicalizer",
                    ),
                ],
            ),
        },
    )

    choices = _available_fallback_agents(
        cast(HomeAssistant, hass), "conversation.assist_canonicalizer"
    )

    assert choices == {
        "entry-agent-id": "Entry Agent",
        "conversation.openai_conversation": "OpenAI Conversation",
    }


def test_available_fallback_agents_excludes_own_agent_and_entity(
    monkeypatch: pytest.MonkeyPatch,
    fallback_agent_manager_factory: Any,
    mock_conversation_entity_type: type,
) -> None:
    """Exclude the canonicalizer's own entity and agent from fallback choices."""
    data_component_key = object()
    manager = fallback_agent_manager_factory(
        [
            SimpleNamespace(id="entry-agent-id", name="Entry Agent"),
            SimpleNamespace(id="canonicalizer-config-entry-id", name="Assist Canonicalizer Agent"),
        ],
        {"canonicalizer-config-entry-id": mock_conversation_entity_type()},
    )

    monkeypatch.setattr(config_flow, "get_agent_manager", lambda hass: manager)
    monkeypatch.setattr(config_flow, "DATA_COMPONENT", data_component_key)
    monkeypatch.setattr(config_flow, "HOME_ASSISTANT_AGENT", "conversation.home_assistant")
    monkeypatch.setattr(config_flow, "ConversationEntity", mock_conversation_entity_type)

    class MockRegistryEntry:
        """Mock registry entry containing config_entry_id."""

        def __init__(self, config_entry_id: str) -> None:
            """Initialize entry."""
            self.config_entry_id = config_entry_id

    class MockEntity:
        """Mock entity structure."""

        def __init__(
            self,
            entity_id: str,
            name: str,
            config_entry_id: str | None = None,
            unique_id: str | None = None,
        ) -> None:
            """Initialize entity attributes."""
            self.entity_id = entity_id
            self.name = name
            if config_entry_id:
                self.registry_entry = MockRegistryEntry(config_entry_id)
            if unique_id:
                self.unique_id = unique_id

    hass = SimpleNamespace(
        data={
            data_component_key: SimpleNamespace(
                entities=[
                    MockEntity("conversation.openai_conversation", "OpenAI Conversation"),
                    MockEntity(
                        "conversation.assist_canonicalizer",
                        "Assist Canonicalizer",
                        config_entry_id="canonicalizer-config-entry-id",
                    ),
                    MockEntity(
                        "conversation.assist_canonicalizer_2",
                        "Assist Canonicalizer 2",
                        unique_id="canonicalizer-config-entry-id-conversation",
                    ),
                ],
            ),
        },
    )

    choices = _available_fallback_agents(cast(HomeAssistant, hass), "canonicalizer-config-entry-id")

    assert choices == {
        "entry-agent-id": "Entry Agent",
        "conversation.openai_conversation": "OpenAI Conversation",
    }


def test_entity_exclusion_is_disabled_without_an_agent_id() -> None:
    """Do not infer canonicalizer ownership when no exclusion ID is available."""
    entity = SimpleNamespace(
        unique_id="None-conversation",
        registry_entry=SimpleNamespace(config_entry_id=None),
    )

    assert not config_flow._entity_is_excluded(
        entity,
        "conversation.unowned",
        None,
    )


def test_config_schema_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that _config_schema returns correct types and validation fields."""
    monkeypatch.setattr(config_flow, "HOME_ASSISTANT_AGENT", "conversation.home_assistant")
    monkeypatch.setattr(
        config_flow,
        "_available_fallback_agents",
        lambda hass, exclude_agent_id: {"conversation.home_assistant": "Home Assistant"},
    )

    hass = SimpleNamespace(data={})
    schema = _config_schema(
        cast(HomeAssistant, hass),
        {
            "min_confidence": 0.5,
            "min_margin": 0.1,
        },
    )

    assert isinstance(schema, vol.Schema)
    res: Any = schema(
        {
            "fallback_agent_id": "conversation.home_assistant",
            "confidence": {
                "min_confidence": 0.8,
                "min_margin": 0.05,
            },
            "intent_routing": {
                "intent_routing_mode": "disabled",
                "intent_routing_list": [],
                "intent_routing_allow_exact_match": False,
            },
            "hotword": {
                "enable_hotword": True,
                "hotword": ["Jarvis", "Hey Jarvis"],
                "hotword_min_confidence": 0.90,
            },
        }
    )
    assert res["confidence"]["min_confidence"] == 0.8
    assert res["confidence"]["min_margin"] == 0.05
    assert res["hotword"]["enable_hotword"] is True
    assert res["hotword"]["hotword"] == ["Jarvis", "Hey Jarvis"]
    assert res["hotword"]["hotword_min_confidence"] == 0.90
    assert res["intent_routing"]["intent_routing_mode"] == "disabled"
    assert res["intent_routing"]["intent_routing_list"] == []
    assert res["intent_routing"]["intent_routing_allow_exact_match"] is False


def test_intent_routing_selectors() -> None:
    """Offer registered intents alongside previously selected, unavailable intents."""
    hass = MagicMock()
    handlers = [SimpleNamespace(intent_type=name) for name in ("HassTurnOn", "CustomIntent")]
    with patch.object(intent, "async_get", return_value=handlers) as get_intents:
        schema = _config_schema(hass, {"intent_routing_list": ["RemovedIntent", "HassTurnOn"]})
    get_intents.assert_called_once_with(hass)
    routing_schema = schema.schema["intent_routing"].schema.schema
    mode = routing_schema["intent_routing_mode"]
    assert isinstance(mode, SelectSelector)
    assert mode.config["translation_key"] == "intent_routing_mode"
    assert mode.config["options"] == ["disabled", "blacklist", "whitelist"]
    intents = routing_schema["intent_routing_list"]
    assert isinstance(intents, SelectSelector)
    assert intents.config["multiple"] is True
    assert intents.config["options"] == [
        {"value": "CustomIntent", "label": "CustomIntent"},
        {"value": "HassTurnOn", "label": "HassTurnOn"},
        {"value": "RemovedIntent", "label": "RemovedIntent (Unavailable)"},
    ]
    assert isinstance(routing_schema["intent_routing_allow_exact_match"], BooleanSelector)
    defaults = schema({})
    assert defaults["intent_routing"]["intent_routing_list"] == ["RemovedIntent", "HassTurnOn"]


def test_config_schema_section_order_and_grouping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Group fields in the requested order with expandable section separators."""
    monkeypatch.setattr(config_flow, "HOME_ASSISTANT_AGENT", "conversation.home_assistant")
    monkeypatch.setattr(
        config_flow,
        "_available_fallback_agents",
        lambda hass, exclude_agent_id: {"conversation.home_assistant": "Home Assistant"},
    )
    schema = _config_schema(cast(HomeAssistant, SimpleNamespace(data={})))

    assert list(schema.schema) == [
        "fallback_agent_id",
        "confidence",
        "intent_routing",
        "hotword",
    ]
    assert list(schema.schema["confidence"].schema.schema) == ["min_confidence", "min_margin"]
    assert list(schema.schema["intent_routing"].schema.schema) == [
        "intent_routing_mode",
        "intent_routing_list",
        "intent_routing_allow_exact_match",
    ]
    assert list(schema.schema["hotword"].schema.schema) == [
        "enable_hotword",
        "hotword",
        "hotword_min_confidence",
    ]
    assert schema.schema["confidence"].options == {"collapsed": False}
    assert schema.schema["intent_routing"].options == {"collapsed": False}
    assert schema.schema["hotword"].options == {"collapsed": False}


def test_config_schema_hotword_normalization_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _config_schema handles hotword normalization and defaults correctly."""
    monkeypatch.setattr(config_flow, "HOME_ASSISTANT_AGENT", "conversation.home_assistant")
    monkeypatch.setattr(
        config_flow,
        "_available_fallback_agents",
        lambda hass, exclude_agent_id: {"conversation.home_assistant": "Home Assistant"},
    )
    hass = SimpleNamespace(data={})

    # 1. No defaults specified -> uses system defaults
    schema_default = _config_schema(cast(HomeAssistant, hass))
    res_default: Any = schema_default({})
    assert res_default["hotword"]["enable_hotword"] is False
    assert res_default["hotword"]["hotword"] == []
    assert res_default["hotword"]["hotword_min_confidence"] == 0.85

    # 2. String hotword default is normalized to list
    schema_str = _config_schema(
        cast(HomeAssistant, hass),
        {"hotword": "Jarvis"},
    )
    res_str: Any = schema_str({})
    assert res_str["hotword"]["hotword"] == ["Jarvis"]


@pytest.mark.asyncio
async def test_setup_validates_routing_and_retains_input() -> None:
    """Display both field errors and let the user correct the routing configuration."""
    flow = AssistCanonicalizerConfigFlow()
    flow.hass = MagicMock()
    values: dict[str, object] = {
        "intent_routing_mode": "blacklist",
        "intent_routing_list": [],
        "intent_routing_allow_exact_match": True,
        "fallback_agent_id": HOME_ASSISTANT_AGENT,
    }
    with (
        patch.object(flow, "_async_current_entries", return_value=[]),
        patch.object(flow, "async_show_form") as show,
        patch.object(flow, "async_create_entry") as create,
        patch(
            "custom_components.assist_canonicalizer.intent_routing.async_get_agent",
            side_effect=lambda hass, agent_id: SimpleNamespace(available=True),
        ),
    ):
        await flow.async_step_user(values)
        create.assert_not_called()
        assert show.call_args.kwargs["errors"] == {
            "intent_routing": "intent_routing_empty",
            "fallback_agent_id": "intent_routing_fallback",
        }
        defaults = show.call_args.kwargs["data_schema"]({})
        assert defaults["intent_routing"]["intent_routing_mode"] == "blacklist"
        assert defaults["intent_routing"]["intent_routing_allow_exact_match"] is True
        corrected = {
            **values,
            "intent_routing_list": ["CustomIntent"],
            "fallback_agent_id": "conversation.external",
        }
        await flow.async_step_user(corrected)
        create.assert_called_once_with(title="Assist Canonicalizer", data=corrected)


@pytest.mark.asyncio
async def test_setup_flattens_section_input_into_flat_config() -> None:
    """Store UI section values using the existing flat configuration keys."""
    flow = AssistCanonicalizerConfigFlow()
    flow.hass = MagicMock()
    section_input: dict[str, object] = {
        "fallback_agent_id": HOME_ASSISTANT_AGENT,
        "confidence": {"min_confidence": 0.6, "min_margin": 0.05},
        "intent_routing": {
            "intent_routing_mode": "disabled",
            "intent_routing_list": [],
            "intent_routing_allow_exact_match": False,
        },
        "hotword": {
            "enable_hotword": True,
            "hotword": ["Jarvis"],
            "hotword_min_confidence": 0.9,
        },
    }
    with (
        patch.object(flow, "_async_current_entries", return_value=[]),
        patch.object(flow, "async_create_entry") as create,
    ):
        await flow.async_step_user(section_input)
    create.assert_called_once_with(
        title="Assist Canonicalizer",
        data={
            "fallback_agent_id": HOME_ASSISTANT_AGENT,
            "min_confidence": 0.6,
            "min_margin": 0.05,
            "intent_routing_mode": "disabled",
            "intent_routing_list": [],
            "intent_routing_allow_exact_match": False,
            "enable_hotword": True,
            "hotword": ["Jarvis"],
            "hotword_min_confidence": 0.9,
        },
    )


@pytest.mark.asyncio
async def test_options_flattens_section_input_into_flat_options() -> None:
    """Store sectioned options using the existing flat configuration keys."""
    entry = MockConfigEntry(
        domain="assist_canonicalizer",
        entry_id="test_entry_id",
        data={},
        options={},
    )
    flow = AssistCanonicalizerOptionsFlow(entry)
    flow.hass = MagicMock()
    section_input: dict[str, object] = {
        "fallback_agent_id": HOME_ASSISTANT_AGENT,
        "confidence": {"min_confidence": 0.6, "min_margin": 0.05},
        "intent_routing": {
            "intent_routing_mode": "disabled",
            "intent_routing_list": [],
            "intent_routing_allow_exact_match": False,
        },
        "hotword": {
            "enable_hotword": True,
            "hotword": ["Jarvis"],
            "hotword_min_confidence": 0.9,
        },
    }
    with (
        patch.object(flow, "async_show_form"),
        patch.object(flow, "async_create_entry") as create,
    ):
        await flow.async_step_init(section_input)
    create.assert_called_once_with(
        title="",
        data={
            "fallback_agent_id": HOME_ASSISTANT_AGENT,
            "min_confidence": 0.6,
            "min_margin": 0.05,
            "intent_routing_mode": "disabled",
            "intent_routing_list": [],
            "intent_routing_allow_exact_match": False,
            "enable_hotword": True,
            "hotword": ["Jarvis"],
            "hotword_min_confidence": 0.9,
        },
    )


@pytest.mark.asyncio
async def test_options_validate_effective_routing_settings() -> None:
    """Validate partial changes against existing data and preserve unrelated options."""
    entry = MockConfigEntry(
        domain="assist_canonicalizer",
        data={
            "intent_routing_mode": "whitelist",
            "intent_routing_list": ["CustomIntent"],
            "fallback_agent_id": "conversation.external",
        },
        options={"min_margin": 0.1},
    )
    flow = AssistCanonicalizerOptionsFlow(entry)
    flow.hass = MagicMock()
    with (
        patch.object(flow, "async_show_form") as show,
        patch.object(flow, "async_create_entry") as create,
        patch(
            "custom_components.assist_canonicalizer.intent_routing.async_get_agent",
            side_effect=lambda hass, agent_id: SimpleNamespace(available=True),
        ),
    ):
        await flow.async_step_init({"intent_routing_list": []})
        assert show.call_args.kwargs["errors"] == {"intent_routing": "intent_routing_empty"}
        await flow.async_step_init({"fallback_agent_id": entry.entry_id})
        assert show.call_args.kwargs["errors"] == {"fallback_agent_id": "intent_routing_fallback"}
        create.assert_not_called()
        await flow.async_step_init({"intent_routing_allow_exact_match": True})
        create.assert_called_once_with(
            title="", data={"min_margin": 0.1, "intent_routing_allow_exact_match": True}
        )


@pytest.mark.asyncio
async def test_config_flow_steps() -> None:
    """Test user step options in config flow."""
    flow = AssistCanonicalizerConfigFlow()
    flow.hass = MagicMock()

    # 1. Existing entries aborts
    with (
        patch.object(flow, "_async_current_entries", return_value=["existing_entry"]),
        patch.object(flow, "async_abort", return_value="abort_result") as mock_abort,
    ):
        res = await flow.async_step_user(None)
        assert res == "abort_result"
        mock_abort.assert_called_once_with(reason="single_instance_allowed")

    # 2. No user input shows form
    with (
        patch.object(flow, "_async_current_entries", return_value=[]),
        patch.object(flow, "async_show_form", return_value="show_form_result"),
    ):
        res = await flow.async_step_user(None)
        assert res == "show_form_result"

    # 3. User input valid creates entry
    with (
        patch.object(flow, "_async_current_entries", return_value=[]),
        patch.object(
            flow, "async_create_entry", return_value="create_entry_result"
        ) as mock_create_entry,
    ):
        valid_input = {}
        res = await flow.async_step_user(valid_input)
        assert res == "create_entry_result"
        mock_create_entry.assert_called_once_with(
            title="Assist Canonicalizer",
            data=valid_input,
        )


@pytest.mark.asyncio
async def test_options_flow_steps() -> None:
    """Test options step flow options."""
    entry = MockConfigEntry(
        domain="assist_canonicalizer",
        entry_id="test_entry_id",
        data={},
        options={},
    )

    flow = AssistCanonicalizerOptionsFlow(entry)
    flow.hass = MagicMock()

    # 1. No input shows form
    with patch.object(flow, "async_show_form", return_value="show_form_result"):
        res = await flow.async_step_init(None)
        assert res == "show_form_result"

    # 2. Valid input creates options entry
    with patch.object(
        flow, "async_create_entry", return_value="create_entry_result"
    ) as mock_create_entry:
        valid_input = {}
        res = await flow.async_step_init(valid_input)
        assert res == "create_entry_result"
        mock_create_entry.assert_called_once_with(
            title="",
            data=valid_input,
        )
