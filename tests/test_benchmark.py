"""Security and architecture boundaries for the authoritative live benchmark."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from ulid_transform import ulid_to_bytes

from tools import benchmark


def test_live_benchmark_has_no_production_reimplementation_imports() -> None:
    """Keep production ranking and in-process recognition out of the live runner."""
    module = ast.parse(Path("tools/benchmark.py").read_text(encoding="utf-8"))
    imported_modules = {
        alias.name
        for node in ast.walk(module)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {node.module or "" for node in ast.walk(module) if isinstance(node, ast.ImportFrom)}
    forbidden_suffixes = {
        "candidate",
        "grammar_loader",
        "ranking",
        "rehydration",
        "runtime",
        "hassil.recognize",
    }

    assert not {
        imported
        for imported in imported_modules
        if any(imported.endswith(suffix) for suffix in forbidden_suffixes)
    }


def test_case_request_ids_are_not_valid_ulids() -> None:
    """Keep request correlation when Home Assistant starts a new chat session."""
    case = benchmark.BenchmarkCase(
        case_id="de-001",
        language="de",
        query="schalte das wohnzimmerlicht ein",
        oracle="intent_slot",
        category="turn_on",
        expected_intent="HassTurnOn",
        expected_canonical="schalte das Wohnzimmerlicht ein",
        expected_slots={},
        expected_fallback=False,
        satellite_id=None,
        expected_response_type=None,
        expected_target_id=None,
        expected_state=None,
        setup=None,
    )

    conversation_id = benchmark._case_request_id("canonical", case, "measure", 0)
    baseline_conversation_id = benchmark._case_request_id("hassil", case, "measure", 0)

    assert conversation_id == "benchmark-canonical-de-001-measure-0"
    assert baseline_conversation_id == "benchmark-hassil-de-001-measure-0"
    for request_id in (conversation_id, baseline_conversation_id):
        with pytest.raises(ValueError, match="26 character"):
            ulid_to_bytes(request_id)


def test_live_benchmark_cli_exposes_only_managed_execution() -> None:
    """Reject external-instance, credential, and offline execution switches."""
    parser = benchmark._parser()
    help_text = parser.format_help()

    assert not {
        "--attach",
        "--offline",
        "--skip-hassil",
        "--target",
        "--token",
        "--url",
    }.intersection(help_text.split())
    assert benchmark.BENCHMARK_SCHEMA_VERSION >= 4


def test_live_benchmark_rejects_outputs_resolving_to_the_same_path(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compare output destinations after repository-safe path resolution."""
    parser = benchmark._parser()
    args = parser.parse_args(
        [
            "--output-json",
            "scratch/benchmark/nested/../report",
            "--output-markdown",
            "scratch/benchmark/report",
        ]
    )

    benchmark._validate_cli_arguments(parser, args)
    with pytest.raises(SystemExit) as exc_info:
        benchmark._safe_cli_arguments(parser, args)

    assert exc_info.value.code == 2
    assert "--output-json and --output-markdown must be different paths" in capsys.readouterr().err


def test_safe_cli_arguments_preserves_uncustomized_namespace_values() -> None:
    """Carry future parser arguments forward without another manual field list."""
    parser = benchmark._parser()
    args = parser.parse_args([])
    args.future_option = "preserved"

    safe_args = benchmark._safe_cli_arguments(parser, args)

    assert safe_args.future_option == "preserved"
    assert safe_args.cases == benchmark.REAL_WORLD_DATASET_DIR.resolve()


def test_live_benchmark_list_cases_reports_load_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Convert invalid case-suite input into a normal parser error."""
    invalid_cases = tmp_path / "invalid.json"
    invalid_cases.write_text("{", encoding="utf-8")
    parser = benchmark._parser()
    args = parser.parse_args(["--cases", str(invalid_cases), "--list-cases"])

    with pytest.raises(SystemExit) as exc_info:
        benchmark._list_selected_cases(parser, args)

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "Unable to load benchmark case suite" in error
    assert str(invalid_cases) in error


def test_live_benchmark_global_threshold_rejects_missing_metric() -> None:
    """Do not treat an absent global maximum-rate metric as zero."""
    args = benchmark._parser().parse_args(["--max-fallback-rate", "10"])

    with pytest.raises(
        benchmark.BenchmarkError,
        match="summary metric 'fallback_rate_pct' is missing",
    ):
        benchmark._global_threshold_failures(args, {})

    assert benchmark._global_threshold_failures(args, {"fallback_rate_pct": 5.0}) == []


def test_live_benchmark_global_accuracy_threshold_uses_hassil_first_metric() -> None:
    """Count shortcut-protected cases in the global production accuracy gate."""
    args = benchmark._parser().parse_args(["--min-intent-slot-accuracy", "90"])

    assert (
        benchmark._global_threshold_failures(
            args,
            {
                "canonicalizer_accuracy_pct": 90.0,
                "intent_slot_accuracy_pct": 0.0,
            },
        )
        == []
    )
    assert benchmark._global_threshold_failures(
        args,
        {
            "canonicalizer_accuracy_pct": 89.0,
            "intent_slot_accuracy_pct": 100.0,
        },
    ) == ["production accuracy 89.00% is below 90.00%"]


def test_live_benchmark_language_threshold_rejects_missing_metric() -> None:
    """Do not treat an absent language maximum-rate metric as zero."""
    args = benchmark._parser().parse_args(["--max-language-fallback-rate", "10"])

    with pytest.raises(
        benchmark.BenchmarkError,
        match="summary metric 'fallback_rate_pct' is missing for EN",
    ):
        benchmark._language_threshold_failures(args, {"en": {}})


def test_live_benchmark_language_accuracy_threshold_uses_hassil_first_metric() -> None:
    """Count shortcut-protected cases in each language production accuracy gate."""
    args = benchmark._parser().parse_args(["--min-language-intent-slot-accuracy", "90"])

    assert (
        benchmark._language_threshold_failures(
            args,
            {
                "en": {
                    "canonicalizer_accuracy_pct": 90.0,
                    "intent_slot_accuracy_pct": 0.0,
                }
            },
        )
        == []
    )
    assert benchmark._language_threshold_failures(
        args,
        {
            "en": {
                "canonicalizer_accuracy_pct": 89.0,
                "intent_slot_accuracy_pct": 100.0,
            }
        },
    ) == ["EN: production accuracy 89.00% is below 90.00%"]


def test_live_benchmark_redacts_ephemeral_credentials_from_failure_text() -> None:
    """Prevent generated onboarding and bearer secrets from reaching artifacts."""
    secret = "do-not-leak-token"
    sanitized = benchmark._sanitize_text(
        f'{{"password":"{secret}","access_token":"{secret}"}} Authorization: Bearer {secret}'
    )

    assert secret not in sanitized
    assert sanitized.count("<redacted>") == 3


@pytest.mark.asyncio
async def test_live_benchmark_configures_managed_http_endpoint() -> None:
    """Stage the loopback endpoint when Home Assistant is using its default config."""
    websocket = SimpleNamespace(
        receive_json=AsyncMock(
            side_effect=[
                {"type": "auth_required"},
                {"type": "auth_ok"},
                {
                    "id": 1,
                    "type": "result",
                    "success": True,
                    "result": {
                        "active_config_type": "default",
                        "default": {"server_port": benchmark.PORT},
                    },
                },
                {
                    "id": 2,
                    "type": "result",
                    "success": True,
                    "result": {"restart": True},
                },
            ]
        ),
        send_json=AsyncMock(),
        close=AsyncMock(),
    )
    session = MagicMock(spec=benchmark.aiohttp.ClientSession)
    session.ws_connect = AsyncMock(return_value=websocket)

    restart = await benchmark._configure_managed_http_config(session, "secret-token")

    assert restart is True
    assert [call.args[0] for call in websocket.send_json.await_args_list] == [
        {"type": "auth", "access_token": "secret-token"},
        {"id": 1, "type": "http/config"},
        {
            "id": 2,
            "type": "http/config/configure",
            "config": {
                "server_host": [benchmark.HOST],
                "server_port": benchmark.PORT,
            },
        },
    ]
    websocket.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_live_benchmark_promotes_managed_pending_http_config() -> None:
    """Confirm the exact managed pending HTTP config before its auto-revert."""
    websocket = SimpleNamespace(
        receive_json=AsyncMock(
            side_effect=[
                {"type": "auth_required"},
                {"type": "auth_ok"},
                {
                    "id": 1,
                    "type": "result",
                    "success": True,
                    "result": {
                        "active_config_type": "pending",
                        "pending": {
                            "server_host": [benchmark.HOST],
                            "server_port": benchmark.PORT,
                        },
                    },
                },
                {"id": 2, "type": "result", "success": True, "result": None},
            ]
        ),
        send_json=AsyncMock(),
        close=AsyncMock(),
    )
    session = MagicMock(spec=benchmark.aiohttp.ClientSession)
    session.ws_connect = AsyncMock(return_value=websocket)

    promoted = await benchmark._confirm_managed_http_config(session, "secret-token")

    assert promoted is True
    assert [call.args[0] for call in websocket.send_json.await_args_list] == [
        {"type": "auth", "access_token": "secret-token"},
        {"id": 1, "type": "http/config"},
        {"id": 2, "type": "http/config/promote"},
    ]
    websocket.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_live_benchmark_leaves_stable_http_config_unchanged() -> None:
    """Avoid promotion when Home Assistant is already using stable HTTP config."""
    websocket = SimpleNamespace(
        receive_json=AsyncMock(
            side_effect=[
                {"type": "auth_required"},
                {"type": "auth_ok"},
                {
                    "id": 1,
                    "type": "result",
                    "success": True,
                    "result": {
                        "active_config_type": "stable",
                        "stable": {
                            "server_host": [benchmark.HOST],
                            "server_port": benchmark.PORT,
                        },
                        "pending": None,
                    },
                },
            ]
        ),
        send_json=AsyncMock(),
        close=AsyncMock(),
    )
    session = MagicMock(spec=benchmark.aiohttp.ClientSession)
    session.ws_connect = AsyncMock(return_value=websocket)

    promoted = await benchmark._confirm_managed_http_config(session, "secret-token")

    assert promoted is False
    assert [call.args[0] for call in websocket.send_json.await_args_list] == [
        {"type": "auth", "access_token": "secret-token"},
        {"id": 1, "type": "http/config"},
    ]
    websocket.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_live_benchmark_rejects_unexpected_pending_http_config() -> None:
    """Never promote a pending HTTP config outside the managed endpoint contract."""
    websocket = SimpleNamespace(
        receive_json=AsyncMock(
            side_effect=[
                {"type": "auth_required"},
                {"type": "auth_ok"},
                {
                    "id": 1,
                    "type": "result",
                    "success": True,
                    "result": {
                        "active_config_type": "pending",
                        "pending": {
                            "server_host": ["0.0.0.0"],
                            "server_port": benchmark.PORT,
                        },
                    },
                },
            ]
        ),
        send_json=AsyncMock(),
        close=AsyncMock(),
    )
    session = MagicMock(spec=benchmark.aiohttp.ClientSession)
    session.ws_connect = AsyncMock(return_value=websocket)

    with pytest.raises(
        benchmark.BenchmarkError,
        match="pending HTTP config differs from the managed loopback endpoint",
    ):
        await benchmark._confirm_managed_http_config(session, "secret-token")

    assert {"id": 2, "type": "http/config/promote"} not in [
        call.args[0] for call in websocket.send_json.await_args_list
    ]
    websocket.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_live_benchmark_policy_failure_omits_process_log_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep unrelated Home Assistant warnings out of actionable policy failures."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    managed = object()
    live = SimpleNamespace(suite_failures=[])
    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)

    async def successful_async_step(*_args: object, **_kwargs: object) -> None:
        """Stand in for a successful asynchronous lifecycle operation."""
        return

    async def start_home_assistant(_config_dir: Path) -> object:
        """Return the opaque managed-process test double."""
        return managed

    async def run_live_session(*_args: object, **_kwargs: object) -> SimpleNamespace:
        """Return the completed managed-session test double."""
        return live

    def raise_policy_failure(*_args: object, **_kwargs: object) -> None:
        """Model an actionable report-policy failure."""
        raise benchmark.BenchmarkError("Benchmark threshold failures:\n- expected failure")

    def unexpected_log_tail(_managed: object) -> str:
        """Fail if policy enforcement attempts to read infrastructure logs."""
        pytest.fail("Policy failures must not request the Home Assistant process log")

    monkeypatch.setattr(benchmark, "_benchmark_inputs", lambda _args: object())
    monkeypatch.setattr(benchmark, "_assert_port_available", lambda: None)
    monkeypatch.setattr(benchmark, "_create_config_dir", lambda: config_dir)
    monkeypatch.setattr(benchmark, "_run_config_check", successful_async_step)
    monkeypatch.setattr(benchmark, "_start_home_assistant", start_home_assistant)
    monkeypatch.setattr(benchmark.aiohttp, "ClientSession", lambda **_kwargs: session)
    monkeypatch.setattr(benchmark, "_run_live_benchmark_session", run_live_session)
    monkeypatch.setattr(
        benchmark,
        "_build_benchmark_report",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(benchmark, "_stop_home_assistant", successful_async_step)
    monkeypatch.setattr(benchmark, "_finalize_benchmark_report", raise_policy_failure)
    monkeypatch.setattr(benchmark, "_log_tail", unexpected_log_tail)

    with pytest.raises(
        benchmark.BenchmarkError,
        match="Benchmark threshold failures",
    ) as exc_info:
        await benchmark.run_benchmark(benchmark._parser().parse_args([]))

    assert "Home Assistant process log tail" not in str(exc_info.value)


def test_language_smoke_accepts_deterministic_safe_fallback() -> None:
    """Treat fallback as observed compatibility behavior when live execution succeeds."""
    observation: dict[str, object] = {
        "response_type": "action_done",
        "error_code": None,
        "intent": "HassTurnOn",
        "slots": {"name": "Living Room Lamp"},
        "entity_ids": ["light.living_room_rgbww_lights"],
        "target_state": "on",
        "domain_states": {
            "light.kitchen_main_light": "off",
            "light.living_room_rgbww_lights": "on",
        },
        "fallback_reason": "low_confidence",
        "recognition_kind": None,
    }

    assert benchmark._language_smoke_observation_succeeded(
        observation,
        "light.living_room_rgbww_lights",
        {"name": "Living Room Lamp"},
    )


@pytest.mark.parametrize(
    ("drift", "value"),
    [
        ("entity_ids", ["light.kitchen_main_light", "light.living_room_rgbww_lights"]),
        ("slots", {"area": "Kitchen", "name": "Living Room Lamp"}),
        (
            "domain_states",
            {
                "light.kitchen_main_light": "on",
                "light.living_room_rgbww_lights": "on",
            },
        ),
    ],
)
def test_language_smoke_rejects_target_semantic_drift(drift: str, value: object) -> None:
    """Reject broadened resolution, selector drift, and bystander side effects."""
    observation: dict[str, object] = {
        "response_type": "action_done",
        "error_code": None,
        "intent": "HassTurnOn",
        "slots": {"name": "Living Room Lamp"},
        "entity_ids": ["light.living_room_rgbww_lights"],
        "target_state": "on",
        "domain_states": {
            "light.kitchen_main_light": "off",
            "light.living_room_rgbww_lights": "on",
        },
        drift: value,
    }
    assert not benchmark._language_smoke_observation_succeeded(
        observation,
        "light.living_room_rgbww_lights",
        {"name": "Living Room Lamp"},
    )


def _language_smoke_command(language: str) -> benchmark.LanguageSmokeCommand:
    """Return a minimal typed smoke command for orchestration tests."""
    return benchmark.LanguageSmokeCommand(
        language=language,
        text="turn on the lamp",
        target_entity_id="light.living_room_rgbww_lights",
        target_domain="light",
        expected_slots=(("name", "Living Room Lamp"),),
    )


@pytest.mark.asyncio
async def test_language_smoke_prepares_and_releases_one_language_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound memory by keeping only the active smoke language index resident."""
    events: list[tuple[str, str]] = []

    async def prepare_languages(
        _session: object,
        languages: tuple[str, ...],
    ) -> dict[str, object]:
        """Record preparation of the requested language."""
        language = next(iter(languages))
        events.append(("prepare", language))
        return {language: {"candidate_count": 1}}

    async def release_language_indexes(_session: object, language: str | None) -> None:
        """Record release of one language or all languages."""
        events.append(("release", "" if language is None else language))

    async def execute_command(
        _session: object,
        command: benchmark.LanguageSmokeCommand,
        _agent_id: str,
    ) -> dict[str, object]:
        """Record execution of one smoke command."""
        events.append(("execute", command.language))
        return {"language": command.language}

    monkeypatch.setattr(benchmark, "_prepare_languages", prepare_languages)
    monkeypatch.setattr(benchmark, "_release_language_indexes", release_language_indexes)
    monkeypatch.setattr(benchmark, "_execute_language_smoke_command", execute_command)

    results, prepared = await benchmark._execute_language_smoke(
        MagicMock(),
        (_language_smoke_command("de"), _language_smoke_command("fr")),
        "agent",
    )

    assert results == [{"language": "de"}, {"language": "fr"}]
    assert prepared == {"de": {"candidate_count": 1}, "fr": {"candidate_count": 1}}
    assert events == [
        ("release", ""),
        ("prepare", "de"),
        ("execute", "de"),
        ("release", "de"),
        ("prepare", "fr"),
        ("execute", "fr"),
        ("release", "fr"),
    ]


@pytest.mark.asyncio
async def test_language_smoke_releases_language_when_requests_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not retain an index for a smoke language whose requests raised."""
    executed: list[str] = []
    released: list[str | None] = []

    async def prepare_languages(
        _session: object,
        languages: tuple[str, ...],
    ) -> dict[str, object]:
        """Record preparation of the requested language."""
        return {next(iter(languages)): {"candidate_count": 1}}

    async def release_language_indexes(_session: object, language: str | None) -> None:
        """Record release of one language or all languages."""
        released.append(language)

    async def execute_command(
        _session: object,
        command: benchmark.LanguageSmokeCommand,
        _agent_id: str,
    ) -> dict[str, object]:
        """Record and fail one smoke request."""
        executed.append(command.language)
        raise benchmark.BenchmarkError("smoke failed")

    monkeypatch.setattr(benchmark, "_prepare_languages", prepare_languages)
    monkeypatch.setattr(benchmark, "_release_language_indexes", release_language_indexes)
    monkeypatch.setattr(benchmark, "_execute_language_smoke_command", execute_command)

    with pytest.raises(benchmark.BenchmarkError, match="smoke failed"):
        await benchmark._execute_language_smoke(
            MagicMock(),
            (_language_smoke_command("de"),),
            "agent",
        )

    assert executed == ["de"]
    assert released == [None, "de"]


@pytest.mark.asyncio
async def test_domain_entity_states_observes_only_the_managed_target_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build a deterministic state map used to detect bystander changes."""
    request_json = AsyncMock(
        return_value=[
            {"entity_id": "switch.coffee_machine", "state": "off"},
            {"entity_id": "light.living_room_rgbww_lights", "state": "on"},
            {"entity_id": "light.kitchen_main_light", "state": "off"},
        ]
    )
    monkeypatch.setattr(benchmark, "_request_json", request_json)
    session = MagicMock()

    assert await benchmark._domain_entity_states(session, "light") == {
        "light.kitchen_main_light": "off",
        "light.living_room_rgbww_lights": "on",
    }
    request_json.assert_awaited_once_with(session, "GET", "/api/states")


def test_benchmark_warnings_detects_prohibited_hassil_passes() -> None:
    """Warn when HassIL passes prohibited categories like complex_distortion or spelling_mistake."""
    cases = [
        {
            "id": "en-106",
            "language": "en",
            "category": "spelling_mistake",
            "query": "turm on bathroom fan",
            "hassil_baseline_passed": True,
        },
        {
            "id": "en-120",
            "language": "en",
            "category": "complex_distortion",
            "query": "pls turm on the offise light",
            "hassil_baseline_passed": True,
        },
        {
            "id": "en-001",
            "language": "en",
            "category": "exact_match",
            "query": "turn on the light",
            "hassil_baseline_passed": True,
        },
        {
            "id": "en-050",
            "language": "en",
            "category": "spelling_mistake",
            "query": "turn off lite",
            "hassil_baseline_passed": False,
        },
    ]

    warnings = benchmark._benchmark_warnings(cases)

    assert len(warnings) == 2
    assert "en-106" in warnings[0]
    assert "spelling_mistake" in warnings[0]
    assert "en-120" in warnings[1]
    assert "complex_distortion" in warnings[1]


def test_benchmark_warnings_detects_prohibited_category_partial_pass() -> None:
    """Warn when HassIL partially passes a prohibited category across iterations."""
    cases = [
        {
            "id": "en-106",
            "language": "en",
            "category": "spelling_mistake",
            "query": "turm on bathroom fan",
            "hassil_baseline_measured_passes": 1,
            "hassil_baseline_passed": False,
        },
        {
            "id": "en-001",
            "language": "en",
            "category": "exact_match",
            "query": "turn on the light",
            "hassil_baseline_measured_passes": 1,
            "hassil_baseline_passed": False,
        },
        {
            "id": "en-050",
            "language": "en",
            "category": "spelling_mistake",
            "query": "turn off lite",
            "hassil_baseline_measured_passes": 0,
            "hassil_baseline_passed": False,
        },
    ]

    warnings = benchmark._benchmark_warnings(cases)

    assert len(warnings) == 1
    assert "en-106" in warnings[0]
    assert "spelling_mistake" in warnings[0]
    assert "turm on bathroom fan" in warnings[0]


def test_benchmark_write_markdown_includes_warnings_section(tmp_path: Path) -> None:
    """Render the warnings section in markdown reports when warnings are present."""
    report = {
        "environment": {
            "homeassistant_version": "2026.9.0",
            "python_version": "3.14.0",
            "fixture": {"fixture_id": "test", "fingerprint": "abc"},
        },
        "summary": {
            "case_count": 1,
            "passed_cases": 1,
            "canonicalizer_accuracy_pct": 100.0,
            "direct_canonicalizer_accuracy_pct": 100.0,
            "hassil_baseline_accuracy_pct": 100.0,
            "accuracy_uplift_pp": 0.0,
            "recovered_case_count": 0,
            "shortcut_protected_case_count": 0,
            "fallback_rate_pct": 0.0,
            "mismatch_rate_pct": 0.0,
            "direct_canonicalizer_fallback_rate_pct": 0.0,
            "direct_canonicalizer_mismatch_rate_pct": 0.0,
            "latency_ms": {"mean": 1.0, "median": 1.0, "p95": 1.0},
            "hassil_baseline_latency_ms": {"mean": 1.0, "median": 1.0, "p95": 1.0},
        },
        "breakdowns": {"languages": {}, "categories": {}},
        "cases": [
            {
                "id": "en-106",
                "language": "en",
                "category": "spelling_mistake",
                "passed": True,
                "semantic_passed": True,
                "last_observation": {"fallback_observed": False},
                "latency_ms": {"mean": 1.0, "median": 1.0, "p95": 1.0},
            }
        ],
        "warnings": [
            "Case 'en-106' (en) in category 'spelling_mistake' passed HassIL baseline, "
            "but spelling_mistake must not pass HassIL by design: 'turm on bathroom fan'"
        ],
    }

    markdown_path = tmp_path / "report.md"
    benchmark._write_markdown(markdown_path, report)
    content = markdown_path.read_text(encoding="utf-8")

    assert "## Warnings" in content
    assert "en-106" in content
    assert "spelling_mistake" in content


def test_benchmark_finalize_report_enforces_fail_on_warning(tmp_path: Path) -> None:
    """Exit nonzero when --fail-on-warning is enabled and warnings exist."""
    args = benchmark._parser().parse_args(
        [
            "--fail-on-warning",
            "--output-json",
            str(tmp_path / "report.json"),
            "--output-markdown",
            str(tmp_path / "report.md"),
        ]
    )
    report: dict[str, Any] = {
        "cases": [
            {
                "id": "en-106",
                "language": "en",
                "category": "spelling_mistake",
                "query": "turm on bathroom fan",
                "hassil_baseline_passed": True,
                "passed": True,
                "semantic_passed": True,
                "last_observation": {"fallback_observed": False},
                "latency_ms": {"mean": 1.0, "median": 1.0, "p95": 1.0},
            }
        ],
        "summary": {
            "case_count": 1,
            "passed_cases": 1,
            "canonicalizer_accuracy_pct": 100.0,
            "direct_canonicalizer_accuracy_pct": 100.0,
            "hassil_baseline_accuracy_pct": 100.0,
            "accuracy_uplift_pp": 0.0,
            "recovered_case_count": 0,
            "shortcut_protected_case_count": 0,
            "fallback_rate_pct": 0.0,
            "mismatch_rate_pct": 0.0,
            "direct_canonicalizer_fallback_rate_pct": 0.0,
            "direct_canonicalizer_mismatch_rate_pct": 0.0,
            "latency_ms": {"mean": 1.0, "median": 1.0, "p95": 1.0},
            "hassil_baseline_latency_ms": {"mean": 1.0, "median": 1.0, "p95": 1.0},
        },
        "breakdowns": {"languages": {}, "categories": {}},
        "environment": {
            "homeassistant_version": "2026.9.0",
            "python_version": "3.14.0",
            "fixture": {"fixture_id": "test", "fingerprint": "abc"},
        },
    }

    with pytest.raises(benchmark.BenchmarkError, match="Benchmark warnings:"):
        benchmark._finalize_benchmark_report(args, report, [])

    args_no_fail = benchmark._parser().parse_args(
        [
            "--output-json",
            str(tmp_path / "report.json"),
            "--output-markdown",
            str(tmp_path / "report.md"),
        ]
    )
    benchmark._finalize_benchmark_report(args_no_fail, report, [])
