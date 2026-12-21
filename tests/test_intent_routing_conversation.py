"""Exercise intent routing at the Home Assistant conversation boundary."""

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components.conversation import agent_manager
from homeassistant.components.conversation.const import DATA_COMPONENT, HOME_ASSISTANT_AGENT
from homeassistant.helpers.intent import IntentResponseErrorCode

from custom_components.assist_canonicalizer.candidate import Candidate
from custom_components.assist_canonicalizer.conversation import (
    AssistCanonicalizerConversationEntity,
    conversation,
)
from custom_components.assist_canonicalizer.ranking import RankedCandidate, ScoreBreakdown
from custom_components.assist_canonicalizer.runtime import CanonicalizerRuntime
from tests.test_conversation import (
    MockConversationInput,
    _active_pipeline_data,
    _mock_assist_pipeline_const,
)

MEDIA = "HassMediaSearchAndPlay"
LIGHT = "HassTurnOn"
ORIGINAL = "Spiele Weihnachtsmusik"
CANONICAL = "Spiel Weihnachtsmusik ab"
FALLBACK = "conversation.music_assistant"
OTHER_FALLBACK = "conversation.external"


def _recognized(name: str) -> SimpleNamespace:
    """Build the intent result consumed by Home Assistant's recognition adapter."""
    return SimpleNamespace(intent=SimpleNamespace(name=name), entities_list=())


def _candidate(text: str, name: str, score: float = 0.95) -> RankedCandidate:
    """Build a confident candidate with independently controlled intent metadata."""
    return RankedCandidate(
        candidate=Candidate(text=text, intent_name=name),
        scores=ScoreBreakdown(score, score, score, 1.0, score),
    )


class RoutingCase:
    """Run requests through real recognition, confidence gates, and delegation."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Register the default recognizer and a separate, resolvable fallback entity."""
        self.entry = MagicMock(entry_id="canonicalizer", data={})
        self.entry.options = {
            "fallback_agent_id": FALLBACK,
            "intent_routing_mode": "blacklist",
            "intent_routing_list": [MEDIA],
            "min_confidence": 0.6,
            "min_margin": 0.05,
        }
        self.runtime = CanonicalizerRuntime()
        self.runtime.indexes["de"] = MagicMock(candidate_count=2)
        self.entity = AssistCanonicalizerConversationEntity(self.entry, self.runtime)
        self.input = MockConversationInput(ORIGINAL, "de")
        self.recognize = AsyncMock(return_value=_recognized(MEDIA))
        self.agent = SimpleNamespace(
            async_recognize_sentence_trigger=AsyncMock(return_value=None),
            async_recognize_intent=self.recognize,
        )
        manager = SimpleNamespace(default_agent=self.agent)
        monkeypatch.setattr(agent_manager, "get_agent_manager", lambda hass: manager)
        fallback = SimpleNamespace(entity_id=FALLBACK, unique_id="music")
        other = SimpleNamespace(entity_id=OTHER_FALLBACK, unique_id="external")
        agents = {FALLBACK: fallback, OTHER_FALLBACK: other}
        component = SimpleNamespace(entities=list(agents.values()), get_entity=agents.get)
        self.hass = MagicMock(data={DATA_COMPONENT: component})
        # Older HA releases resolve the default agent directly from hass.data.
        if (key := getattr(agent_manager, "DATA_DEFAULT_ENTITY", None)) is not None:
            self.hass.data[key] = self.agent
        self.hass.async_add_executor_job = AsyncMock(side_effect=lambda fn, *args: fn(*args))
        self.entity.hass = self.hass
        self.rank = MagicMock(return_value=(_candidate(CANONICAL, MEDIA),))
        monkeypatch.setattr(CanonicalizerRuntime, "rank_with_dynamic_candidates", self.rank)
        self.converse = AsyncMock(return_value=SimpleNamespace(response=None))
        monkeypatch.setattr(conversation, "async_converse", self.converse)

    async def run(self) -> list[tuple[str, str]]:
        """Return every agent and text actually executed for this turn."""
        self.converse.reset_mock()
        await self.entity._async_process_request(self.input)
        return [(call.kwargs["agent_id"], call.args[1]) for call in self.converse.await_args_list]


@pytest.fixture
def routing(monkeypatch: pytest.MonkeyPatch) -> RoutingCase:
    """Provide independent options, agents, and runtime diagnostics per case."""
    return RoutingCase(monkeypatch)


@pytest.mark.parametrize("mode", [None, "disabled"])
async def test_disabled_only_recognizes_canonical_text(
    routing: RoutingCase, mode: str | None
) -> None:
    """The default and explicit disabled modes add no raw recognition pass."""
    if mode is None:
        del routing.entry.options["intent_routing_mode"]
    else:
        routing.entry.options["intent_routing_mode"] = mode
    assert await routing.run() == [(HOME_ASSISTANT_AGENT, CANONICAL)]
    assert [call.args[0].text for call in routing.recognize.await_args_list] == [CANONICAL]
    routing.agent.async_recognize_sentence_trigger.assert_awaited_once()


@pytest.mark.parametrize(("mode", "listed"), [("blacklist", MEDIA), ("whitelist", LIGHT)])
async def test_original_media_request_preserves_context(
    routing: RoutingCase, mode: str, listed: str
) -> None:
    """Route the German request intact before ranking can change its wording."""
    routing.entry.options.update(intent_routing_mode=mode, intent_routing_list=[listed])
    routing.input.device_id = "living-room"
    routing.input.satellite_id = "assist_satellite.living_room"
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    routing.rank.assert_not_called()
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"
    routing.recognize.assert_awaited_once()
    observed = routing.recognize.await_args_list[0].args[0]
    assert observed.text == ORIGINAL
    assert observed.context is routing.input.context
    assert observed.satellite_id == routing.input.satellite_id
    assert observed.agent_id == HOME_ASSISTANT_AGENT
    assert routing.input.agent_id == "test_agent"
    delegated = routing.converse.await_args_list[0]
    assert delegated.args[2] == routing.input.conversation_id
    assert delegated.args[3] is routing.input.context
    assert delegated.kwargs["language"] == "de"
    assert delegated.kwargs["device_id"] == routing.input.device_id
    if "satellite_id" in inspect.signature(agent_manager.async_converse).parameters:
        assert delegated.kwargs["satellite_id"] == routing.input.satellite_id
    else:
        assert "satellite_id" not in delegated.kwargs


async def test_pipeline_shortcut_obeys_updated_routing(
    routing: RoutingCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apply changed options before the pipeline can execute raw text locally."""
    _mock_assist_pipeline_const(monkeypatch)
    routing.hass.data["assist_pipeline"] = _active_pipeline_data(
        routing.input.context, SimpleNamespace(prefer_local_intents=False)
    )
    routing.entry.options["intent_routing_mode"] = "whitelist"
    assert await routing.run() == [(HOME_ASSISTANT_AGENT, ORIGINAL)]
    routing.entry.options = {**routing.entry.options, "intent_routing_list": [LIGHT]}
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"
    routing.rank.assert_not_called()


@pytest.mark.parametrize("change_on", [ORIGINAL, CANONICAL])
async def test_routing_change_during_recognition(routing: RoutingCase, change_on: str) -> None:
    """A policy and destination saved during recognition apply to the next turn."""

    def recognize(user_input: MockConversationInput) -> SimpleNamespace | None:
        """Simulate an options save during original recognition or candidate preflight."""
        if user_input.text != change_on:
            return None
        routing.entry.options = {
            **routing.entry.options,
            "intent_routing_list": [LIGHT],
            "fallback_agent_id": OTHER_FALLBACK,
        }
        return _recognized(MEDIA)

    routing.recognize.side_effect = recognize
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"

    routing.recognize.side_effect = None
    assert await routing.run() == [(HOME_ASSISTANT_AGENT, CANONICAL)]
    routing.recognize.return_value = _recognized(LIGHT)
    assert await routing.run() == [(OTHER_FALLBACK, ORIGINAL)]


async def test_captured_fallback_goes_offline(routing: RoutingCase) -> None:
    """Do not substitute the newly configured agent when the original goes offline."""

    def recognize(_user_input: MockConversationInput) -> SimpleNamespace:
        """Change the destination and availability before dispatch."""
        routing.entry.options = {**routing.entry.options, "fallback_agent_id": OTHER_FALLBACK}
        routing.hass.data[DATA_COMPONENT].get_entity(FALLBACK).available = False
        return _recognized(MEDIA)

    routing.recognize.side_effect = recognize
    result = await routing.entity._async_process_request(routing.input)
    assert result.response.error_code == IntentResponseErrorCode.UNKNOWN
    routing.converse.assert_not_called()


async def test_plural_recognizer_checks_later_results(routing: RoutingCase) -> None:
    """Block an excluded second parse that HA could try after a target failure."""
    routing.agent.async_recognize_intents = AsyncMock(
        return_value=[_recognized(LIGHT), _recognized(MEDIA)]
    )
    routing.recognize.return_value = _recognized(LIGHT)
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    routing.agent.async_recognize_intents.assert_awaited_once()
    routing.recognize.assert_not_awaited()
    routing.rank.assert_not_called()


@pytest.mark.parametrize("text", [ORIGINAL, CANONICAL])
async def test_exact_exception_allows_same_live_intent(routing: RoutingCase, text: str) -> None:
    """Opting in allows an excluded intent already recognized on the original text."""
    routing.entry.options["intent_routing_allow_exact_match"] = True
    routing.rank.return_value = (_candidate(text, MEDIA),)
    assert await routing.run() == [(HOME_ASSISTANT_AGENT, text)]
    assert routing.recognize.await_args_list[0].kwargs == {}
    assert routing.recognize.await_args_list[1].kwargs == {"strict_intents_only": True}
    assert routing.recognize.await_count == 3
    assert routing.recognize.await_args_list[2].args[0].text == text
    assert routing.runtime.diagnostics.last_fallback_reason is None


async def test_identical_candidate_after_sentence_reload(routing: RoutingCase) -> None:
    """A reload during ranking can change the intent without changing the text."""
    routing.recognize.return_value = _recognized(LIGHT)

    def rank(*args: object, **kwargs: object) -> tuple[RankedCandidate, ...]:
        """Simulate a new grammar taking effect while ranking the old candidate."""
        routing.recognize.return_value = _recognized(MEDIA)
        return (_candidate(ORIGINAL, LIGHT),)

    routing.rank.side_effect = rank
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"


@pytest.mark.parametrize("metadata", [MEDIA, LIGHT])
@pytest.mark.parametrize("raw_intent", [None, LIGHT])
async def test_fuzzy_preflight_requires_same_raw_intent(
    routing: RoutingCase, metadata: str, raw_intent: str | None
) -> None:
    """A different or missing raw parse cannot authorize a blocked live parse."""
    routing.entry.options["intent_routing_allow_exact_match"] = raw_intent is not None
    routing.rank.return_value = (_candidate(CANONICAL, metadata),)
    routing.recognize.side_effect = [
        _recognized(raw_intent) if raw_intent else None,
        _recognized(MEDIA),
    ]
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    assert [call.args[0].text for call in routing.recognize.await_args_list] == [
        ORIGINAL,
        CANONICAL,
    ]
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"


@pytest.mark.parametrize("text", [ORIGINAL, CANONICAL])
async def test_recovery_cannot_execute_blocked_intent(routing: RoutingCase, text: str) -> None:
    """After a local miss, check the recovery parse before a second local call."""
    first = "Schalte das Licht an"
    routing.rank.return_value = (_candidate(first, LIGHT), _candidate(text, MEDIA, 0.8))
    raw = _recognized(LIGHT) if text == ORIGINAL else None
    routing.recognize.side_effect = [raw, _recognized(LIGHT), _recognized(MEDIA)]
    miss = SimpleNamespace(error_code=IntentResponseErrorCode.NO_INTENT_MATCH)
    routing.converse.side_effect = [SimpleNamespace(response=miss), SimpleNamespace(response=None)]
    assert await routing.run() == [(HOME_ASSISTANT_AGENT, first), (FALLBACK, ORIGINAL)]
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"


async def test_recognition_failure_does_not_grant_exact_exception(routing: RoutingCase) -> None:
    """A failed original recognition cannot grant permission to a fuzzy match."""
    routing.entry.options["intent_routing_allow_exact_match"] = True
    routing.recognize.side_effect = [_recognized(MEDIA), RuntimeError("recognizer unavailable")]
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    assert [call.kwargs for call in routing.recognize.await_args_list] == [
        {},
        {"strict_intents_only": True},
    ]
    routing.rank.assert_not_called()
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"


async def test_failing_fallback_is_not_retried_locally(routing: RoutingCase) -> None:
    """Return an error after a single failing fallback invocation."""
    routing.converse.side_effect = RuntimeError("music offline")
    result = await routing.entity._async_process_request(routing.input)
    assert result.response.error_code == IntentResponseErrorCode.UNKNOWN
    routing.converse.assert_awaited_once()
    assert routing.converse.await_args_list[0].kwargs["agent_id"] == FALLBACK
    assert routing.runtime.diagnostics.last_fallback_reason == "intent_routing_bypass"


async def test_strict_miss_cannot_authorize_normal_match(routing: RoutingCase) -> None:
    """Recognize normally before strict matching can cache an empty result."""
    routing.entry.options["intent_routing_allow_exact_match"] = True
    routing.recognize.side_effect = [_recognized(MEDIA), None]
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    assert [call.kwargs for call in routing.recognize.await_args_list] == [
        {},
        {"strict_intents_only": True},
    ]
    routing.rank.assert_not_called()


async def test_blocked_alternative_in_canonical_preflight(routing: RoutingCase) -> None:
    """The original may miss while the corrected text has competing parses."""
    routing.agent.async_recognize_intents = AsyncMock(
        side_effect=[[], [_recognized(LIGHT), _recognized(MEDIA)]]
    )
    routing.rank.return_value = (_candidate(CANONICAL, LIGHT),)
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    assert routing.runtime.diagnostics.recognition_intent == MEDIA


async def test_offline_routing_fallback_prevents_local_execution(routing: RoutingCase) -> None:
    """A vanished fallback must not send blocked text back to the local agent."""
    routing.hass.data[DATA_COMPONENT].get_entity = lambda entity_id: None
    result = await routing.entity._async_process_request(routing.input)
    assert result.response.error_code == IntentResponseErrorCode.UNKNOWN
    routing.converse.assert_not_called()
    routing.rank.assert_not_called()


async def test_explicit_hotword_precedes_intent_routing(routing: RoutingCase) -> None:
    """Preserve hotword stripping and skip all recognition for explicit bypass."""
    routing.entry.options.update(enable_hotword=True, hotword=["Jarvis"])
    routing.input.text = f"Jarvis, {ORIGINAL}"
    assert await routing.run() == [(FALLBACK, ORIGINAL)]
    routing.recognize.assert_not_called()
    routing.rank.assert_not_called()
