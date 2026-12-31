"""Tests for the multi-version Home Assistant compatibility runner."""

import io
import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from tools import validate_compatibility

TEST_DEP_VERSIONS = {"home-assistant-intents": "2026.6.1"}
ASSIST_RUNTIME_VERSIONS = {
    "aiodns": "4.0.0",
    "habluetooth": "7.2.1",
    "ha-ffmpeg": "3.2.2",
    "mutagen": "1.47.0",
    "pymicro-vad": "1.0.1",
    "pyspeex-noise": "1.0.2",
}
COMMON_TEST_DEPS = {
    "hassil": "3.3.0",
    "pytest": "8.3.4",
    "pytest-asyncio": "1.3.0",
    "pytest-cov": "7.0.0",
    "pytest-timeout": "2.4.0",
    "pytest-xdist": "3.8.0",
    "rapidfuzz": "3.14.3",
    "tomlkit": "0.15.1",
}


def test_cleanup_compatibility_bytecode_is_scoped_and_missing_safe(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Remove target bytecode caches without touching siblings or missing paths."""
    target_dir = tmp_path / "venv"
    target_bytecode = target_dir / "package" / "__pycache__"
    sibling_bytecode = tmp_path / "sibling" / "__pycache__"
    target_bytecode.mkdir(parents=True)
    sibling_bytecode.mkdir(parents=True)
    (target_bytecode / "module.pyc").write_bytes(b"target")
    (sibling_bytecode / "module.pyc").write_bytes(b"sibling")

    validate_compatibility._cleanup_compatibility_bytecode(target_dir)
    successful_output = capsys.readouterr()
    validate_compatibility._cleanup_compatibility_bytecode(tmp_path / "missing")
    missing_output = capsys.readouterr()

    assert not target_bytecode.exists()
    assert sibling_bytecode.is_dir()
    assert "STEP_OK: cleanup __pycache__" in successful_output.out
    assert "STEP_OK: cleanup __pycache__" not in missing_output.out
    assert "target directory does not exist" in missing_output.err


def test_cleanup_compatibility_bytecode_rejects_regular_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject an existing cleanup target that is not a directory."""
    target_file = tmp_path / "venv"
    target_file.write_text("not a directory", encoding="utf-8")

    with pytest.raises(RuntimeError, match="cleanup target path is not a directory"):
        validate_compatibility._cleanup_compatibility_bytecode(target_file)

    output = capsys.readouterr()
    assert "STEP_OK: cleanup __pycache__" not in output.out
    assert "STEP_FAILED: cleanup __pycache__" in output.err


def test_cleanup_compatibility_bytecode_cleans_siblings_before_raising(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Clean sibling caches before reporting a removal failure."""
    target_dir = tmp_path / "venv"
    blocked_bytecode = target_dir / "blocked" / "__pycache__"
    removable_bytecode = target_dir / "removable" / "__pycache__"
    blocked_bytecode.mkdir(parents=True)
    removable_bytecode.mkdir(parents=True)
    original_rmtree = validate_compatibility.shutil.rmtree

    def remove_bytecode(path: Path) -> None:
        if path == blocked_bytecode:
            raise PermissionError("permission denied")
        original_rmtree(path)

    monkeypatch.setattr(validate_compatibility.shutil, "rmtree", remove_bytecode)

    with pytest.raises(RuntimeError, match="Compatibility bytecode cleanup failed"):
        validate_compatibility._cleanup_compatibility_bytecode(target_dir)

    assert blocked_bytecode.is_dir()
    assert not removable_bytecode.exists()
    output = capsys.readouterr()
    assert "STEP_OK: cleanup __pycache__" not in output.out
    error = output.err
    assert f"unable to remove {blocked_bytecode}" in error
    assert "permission denied" in error
    assert "STEP_FAILED: cleanup __pycache__" in error


def test_cleanup_compatibility_bytecode_timeout_fails_the_step(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stop a long cleanup at its deadline and report an incomplete step."""
    bytecode_dir = tmp_path / "venv" / "package" / "__pycache__"
    bytecode_dir.mkdir(parents=True)
    final_timestamp = validate_compatibility._CLEANUP_TIMEOUT_SECONDS + 1.0
    timestamps = iter((0.0, final_timestamp))
    monkeypatch.setattr(
        validate_compatibility,
        "monotonic",
        lambda: next(timestamps, final_timestamp),
    )

    with pytest.raises(RuntimeError, match="Compatibility bytecode cleanup failed"):
        validate_compatibility._cleanup_compatibility_bytecode(tmp_path / "venv")

    assert bytecode_dir.is_dir()
    output = capsys.readouterr()
    assert "STEP_OK: cleanup __pycache__" not in output.out
    assert (
        f"timed out after {validate_compatibility._CLEANUP_TIMEOUT_SECONDS} seconds" in output.err
    )
    assert "STEP_FAILED: cleanup __pycache__" in output.err


def test_cleanup_compatibility_bytecode_allows_final_removal_to_cross_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report success when the final cache removal completes after the deadline."""
    removed_bytecode = tmp_path / "venv" / "__pycache__"
    removed_bytecode.mkdir(parents=True)
    final_timestamp = validate_compatibility._CLEANUP_TIMEOUT_SECONDS + 1.0
    current_timestamp = [0.0]
    original_rmtree = validate_compatibility.shutil.rmtree

    def remove_final_bytecode(path: Path) -> None:
        original_rmtree(path)
        current_timestamp[0] = final_timestamp

    monkeypatch.setattr(
        validate_compatibility,
        "monotonic",
        lambda: current_timestamp[0],
    )
    monkeypatch.setattr(validate_compatibility.shutil, "rmtree", remove_final_bytecode)

    validate_compatibility._cleanup_compatibility_bytecode(tmp_path / "venv")

    assert not removed_bytecode.exists()
    output = capsys.readouterr()
    assert "STEP_OK: cleanup __pycache__" in output.out
    assert "timed out after" not in output.err
    assert "STEP_FAILED: cleanup __pycache__" not in output.err


def test_cleanup_compatibility_bytecode_caps_reported_issues(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bound retained cleanup errors while still counting omitted issues."""
    target_dir = tmp_path / "venv"
    issue_count = validate_compatibility._CLEANUP_ISSUE_LIMIT + 2
    for index in range(issue_count):
        (target_dir / f"package_{index}" / "__pycache__").mkdir(parents=True)

    def fail_removal(path: Path) -> None:
        raise PermissionError(f"cannot remove {path}")

    monkeypatch.setattr(validate_compatibility.shutil, "rmtree", fail_removal)

    with pytest.raises(RuntimeError) as raised:
        validate_compatibility._cleanup_compatibility_bytecode(target_dir)

    message = str(raised.value)
    assert message.count("unable to remove") == validate_compatibility._CLEANUP_ISSUE_LIMIT
    assert "2 additional issue(s) omitted" in message


def test_cleanup_compatibility_bytecode_rejects_symlinked_target(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject a symlink root without removing caches from its destination."""
    actual_target = tmp_path / "actual"
    bytecode_dir = actual_target / "package" / "__pycache__"
    bytecode_dir.mkdir(parents=True)
    linked_target = tmp_path / "linked"
    linked_target.symlink_to(actual_target, target_is_directory=True)

    with pytest.raises(RuntimeError, match="refusing to clean symlinked target directory"):
        validate_compatibility._cleanup_compatibility_bytecode(linked_target)

    assert bytecode_dir.is_dir()
    output = capsys.readouterr()
    assert "STEP_OK: cleanup __pycache__" not in output.out
    assert "STEP_FAILED: cleanup __pycache__" in output.err


def test_cleanup_compatibility_bytecode_reports_symlinked_cache(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report a cache symlink without removing its link target."""
    target_dir = tmp_path / "venv"
    cache_target = tmp_path / "external_cache"
    cache_target.mkdir()
    cached_file = cache_target / "module.pyc"
    cached_file.write_bytes(b"external")
    bytecode_link = target_dir / "package" / "__pycache__"
    bytecode_link.parent.mkdir(parents=True)
    bytecode_link.symlink_to(cache_target, target_is_directory=True)

    with pytest.raises(RuntimeError, match="Compatibility bytecode cleanup failed"):
        validate_compatibility._cleanup_compatibility_bytecode(target_dir)

    assert bytecode_link.is_symlink()
    assert cached_file.read_bytes() == b"external"
    output = capsys.readouterr()
    assert f"unable to remove {bytecode_link}" in output.err
    assert "STEP_FAILED: cleanup __pycache__" in output.err


def test_stale_deps_ignore_unpinned_harness_versions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only tracked dependencies should trigger targeted refreshes."""

    def fake_versions(_python_bin: Path, _pinned_versions: dict[str, str]) -> dict[str, str]:
        return {
            "hassil": "3.3.0",
            "home-assistant-intents": "2024.12.4",
            "pytest": "8.3.4",
            "pytest-homeassistant-custom-component": "0.13.205",
            "rapidfuzz": "3.14.3",
        }

    monkeypatch.setattr(
        validate_compatibility,
        "_venv_required_test_dep_versions",
        fake_versions,
    )

    refresh_specs = validate_compatibility._stale_test_deps(
        Path("python"),
        TEST_DEP_VERSIONS,
    )

    assert refresh_specs == ("home-assistant-intents==2026.6.1",)
    output = capsys.readouterr().out
    assert "home-assistant-intents 2024.12.4 -> 2026.6.1" in output
    assert "pytest-homeassistant-custom-component" not in output
    assert "pytest 8.3.4" not in output


def test_missing_harness_is_tracked_by_pinned_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing harness is detected through its pinned dependency version."""

    def fake_versions(_python_bin: Path, _pinned_versions: dict[str, str]) -> dict[str, str]:
        return {
            **ASSIST_RUNTIME_VERSIONS,
            **COMMON_TEST_DEPS,
            "home-assistant-intents": "2026.6.1",
        }

    monkeypatch.setattr(
        validate_compatibility,
        "_venv_required_test_dep_versions",
        fake_versions,
    )

    assert (
        validate_compatibility._missing_required_test_deps(
            Path("python"),
            TEST_DEP_VERSIONS,
        )
        == ()
    )
    assert validate_compatibility._stale_test_deps(
        Path("python"),
        {
            **TEST_DEP_VERSIONS,
            "pytest-homeassistant-custom-component": "0.13.190",
        },
    ) == ("pytest-homeassistant-custom-component==0.13.190",)


def test_missing_dep_uses_targeted_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing package should not force a full harness reinstall."""

    def fake_versions(_python_bin: Path, _pinned_versions: dict[str, str]) -> dict[str, str]:
        return {
            **ASSIST_RUNTIME_VERSIONS,
            **COMMON_TEST_DEPS,
            "pytest-homeassistant-custom-component": "0.13.205",
        }

    monkeypatch.setattr(
        validate_compatibility,
        "_venv_required_test_dep_versions",
        fake_versions,
    )

    assert (
        validate_compatibility._missing_required_test_deps(
            Path("python"),
            TEST_DEP_VERSIONS,
        )
        == ()
    )
    assert validate_compatibility._stale_test_deps(
        Path("python"),
        TEST_DEP_VERSIONS,
    ) == ("home-assistant-intents==2026.6.1",)


def test_required_deps_use_exact_intents_version() -> None:
    """home-assistant-intents should be installed at the exact resolved version."""
    deps = validate_compatibility._required_test_deps({"home-assistant-intents": "2024.12.4"})

    assert "home-assistant-intents==2024.12.4" in deps
    assert "home-assistant-intents" not in deps


@pytest.mark.parametrize(
    ("harness_package", "harness_version"),
    [
        ("pytest-homeassistant-custom-component", "0.13.190"),
        ("pytest-homeassistant", "2026.11.0"),
    ],
)
def test_required_deps_use_exact_harness_version(
    harness_package: str,
    harness_version: str,
) -> None:
    """The Home Assistant test harness should use the matrix's exact version."""
    deps = validate_compatibility._required_test_deps({harness_package: harness_version})

    harness_deps = [
        dep
        for dep in deps
        if validate_compatibility.normalize_package_name(dep.split("==")[0])
        in validate_compatibility._TEST_HARNESS_PACKAGES
    ]
    assert harness_deps == [f"{harness_package}=={harness_version}"]


def test_required_deps_pin_assist_runtime_packages() -> None:
    """Assist pipeline runtime packages should use target Home Assistant pins."""
    pins = ASSIST_RUNTIME_VERSIONS

    deps = validate_compatibility._required_test_deps(pins)

    assert all(f"{package}=={version}" in deps for package, version in pins.items())
    assert not set(pins).intersection(deps)


def test_transitive_compatibility_specs_cap_legacy_pycares() -> None:
    """Prevent future pycares majors from breaking historical aiodns releases."""
    assert validate_compatibility._transitive_compatibility_specs({"aiodns": "3.5.0"}) == [
        "pycares<5"
    ]
    assert validate_compatibility._transitive_compatibility_specs({"aiodns": "4.0.0b1"}) == []
    assert validate_compatibility._transitive_compatibility_specs({"aiodns": "4.0.0"}) == []


def test_refresh_dependencies_preserves_selection_and_legacy_transitive_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply legacy transitive constraints during a targeted dependency refresh."""
    calls: list[tuple[Path, tuple[str, ...], str]] = []

    def record_install(
        python_bin: Path,
        package_args: tuple[str, ...] | list[str],
        step_label: str,
    ) -> None:
        calls.append((python_bin, tuple(package_args), step_label))

    monkeypatch.setattr(validate_compatibility, "_run_uv_pip_install", record_install)
    python_bin = Path("python")
    selected = ("aiodns==3.5.0", "home-assistant-intents==2025.10.1")

    validate_compatibility._refresh_compatibility_dependencies(
        python_bin,
        selected,
        {"aiodns": "3.5.0"},
    )

    assert calls == [
        (
            python_bin,
            (*selected, "pycares<5"),
            "aiodns==3.5.0 home-assistant-intents==2025.10.1",
        )
    ]


def test_venv_dependency_marker_tracks_full_pin_set(tmp_path: Path) -> None:
    """The venv reuse marker should reflect every resolved pinned test dependency."""
    venv_path = tmp_path / "venv"
    venv_path.mkdir()
    pins = {
        "example-dependency": "1.2.3",
        "home-assistant-intents": "2026.6.1",
    }

    assert not validate_compatibility._venv_dependency_marker_matches(venv_path, pins)

    validate_compatibility._write_venv_dependency_marker(venv_path, pins)

    assert validate_compatibility._venv_dependency_marker_matches(
        venv_path,
        {
            "home-assistant-intents": "2026.6.1",
            "example-dependency": "1.2.3",
        },
    )
    assert not validate_compatibility._venv_dependency_marker_matches(
        venv_path,
        {
            "example-dependency": "1.2.4",
            "home-assistant-intents": "2026.6.1",
        },
    )


def test_dependency_marker_mismatch_forces_reinstall(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stale marker should force a full dependency install before venv reuse."""
    venv_path = tmp_path / "venv"
    venv_path.mkdir()
    validate_compatibility._write_venv_dependency_marker(
        venv_path,
        {"home-assistant-intents": "2026.6.1"},
    )

    assert validate_compatibility._dependency_marker_requires_reinstall(
        False,
        venv_path,
        {"home-assistant-intents": "2026.6.2"},
    )
    assert not validate_compatibility._dependency_marker_requires_reinstall(
        True,
        venv_path,
        {"home-assistant-intents": "2026.6.2"},
    )

    output = capsys.readouterr().out
    assert "dependency marker changed" in output


def test_install_dependencies_resets_before_marker_reinstall(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Marker-driven installs should rebuild the venv before installing packages."""
    reset_calls: list[tuple[Path, str]] = []
    run_calls: list[tuple[object, ...]] = []

    def fake_reset_venv(venv_path: Path, py_ver: str) -> None:
        venv_path.mkdir(parents=True, exist_ok=True)
        reset_calls.append((venv_path, py_ver))

    def fake_run(cmd: list[object], **_kwargs: object) -> None:
        run_calls.append(tuple(cmd))

    monkeypatch.setattr(validate_compatibility, "_reset_venv", fake_reset_venv)
    monkeypatch.setattr(validate_compatibility.subprocess, "run", fake_run)

    venv_path = tmp_path / "venv"
    validate_compatibility._install_dependencies(
        venv_path,
        venv_path / "bin" / "python",
        "2026.6.0",
        True,
        (),
        TEST_DEP_VERSIONS,
        py_ver="3.14",
        reset_before_install=True,
    )

    assert reset_calls == [(venv_path, "3.14")]
    assert run_calls[0][:5] == (
        "uv",
        "--no-config",
        "pip",
        "install",
        "--upgrade",
    )
    assert run_calls[0][5:9] == (
        "--prerelease",
        "allow",
        "--python",
        venv_path / "bin" / "python",
    )


def test_install_dependencies_writes_marker_only_after_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Leave the dependency marker stale when bytecode cleanup fails."""
    operations: list[str] = []

    monkeypatch.setattr(
        validate_compatibility,
        "_install_compatibility_dependencies",
        lambda *_args: None,
    )

    def fail_cleanup(_venv_path: Path) -> None:
        operations.append("cleanup")
        raise RuntimeError("cleanup failed")

    def record_marker(
        _venv_path: Path,
        _test_dependency_versions: dict[str, str],
    ) -> None:
        operations.append("marker")

    monkeypatch.setattr(validate_compatibility, "_cleanup_compatibility_bytecode", fail_cleanup)
    monkeypatch.setattr(validate_compatibility, "_write_venv_dependency_marker", record_marker)

    with pytest.raises(RuntimeError, match="cleanup failed"):
        validate_compatibility._install_dependencies(
            tmp_path / "venv",
            tmp_path / "venv" / "bin" / "python",
            "2026.6.0",
            True,
            (),
            TEST_DEP_VERSIONS,
            py_ver="3.14",
        )

    assert operations == ["cleanup"]


def test_run_tests_resets_before_forced_reinstall(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Forced reinstall paths should rebuild the venv before installing packages."""
    venv_path = tmp_path / "venv"
    bin_path = venv_path / "bin"
    bin_path.mkdir(parents=True)
    (bin_path / "python").write_text("", encoding="utf-8")
    (bin_path / "pytest").write_text("", encoding="utf-8")
    reset_flags: list[bool] = []

    monkeypatch.setattr(validate_compatibility, "_get_venv_path", lambda _ha, _py: str(venv_path))
    monkeypatch.setattr(validate_compatibility, "_ensure_venv", lambda _path, _py: False)
    monkeypatch.setattr(
        validate_compatibility,
        "_verify_python_version_compatibility",
        lambda _python, _ha: None,
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_resolve_test_dependency_versions",
        lambda _ha, _harness: TEST_DEP_VERSIONS,
    )
    monkeypatch.setattr(validate_compatibility, "_get_installed_ha_version", lambda _py: "2026.6.0")
    monkeypatch.setattr(
        validate_compatibility,
        "_dependency_marker_requires_reinstall",
        lambda _created, _path, _pins: False,
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_determine_dependency_actions",
        lambda reinstall, _created, _python, _pins: (reinstall, ()),
    )

    def fake_install_dependencies(
        _venv_path: Path,
        _python_bin: Path,
        _ha_ver: str,
        _needs_install: bool,
        _refresh_deps: tuple[str, ...],
        _test_dependency_versions: dict[str, str],
        *,
        py_ver: str,
        reset_before_install: bool = False,
    ) -> None:
        assert py_ver == "3.14"
        reset_flags.append(reset_before_install)

    monkeypatch.setattr(
        validate_compatibility,
        "_install_dependencies",
        fake_install_dependencies,
    )
    monkeypatch.setattr(validate_compatibility, "_verify_harness_pair", lambda *_args: True)
    monkeypatch.setattr(validate_compatibility, "_run_pytest", lambda *_args: None)

    success, ha_version = validate_compatibility._run_tests_for_version(
        "2026.6.0",
        "0.13.330",
        "3.14",
        True,
    )

    assert success
    assert ha_version == "2026.6.0"
    assert reset_flags == [True]


def _create_mock_venv(tmp_path: Path) -> tuple[Path, Path]:
    """Create a fake virtual environment directory structure and python binary."""
    venv_path = tmp_path / "venv"
    python_bin = venv_path / "bin" / "python"
    python_bin.parent.mkdir(parents=True)
    python_bin.write_text("", encoding="utf-8")
    return venv_path, python_bin


def test_prepare_venv_and_install_aborts_before_install_on_incompatible_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Incompatible python versions should abort before dependency installation."""
    venv_path, python_bin = _create_mock_venv(tmp_path)

    monkeypatch.setattr(validate_compatibility, "_ensure_venv", lambda _path, _py: True)

    def fail_compat(_bin: Path, _ha: str) -> None:
        raise ValueError("Python 3.12 does not satisfy Home Assistant 2026.6.0 constraint '>=3.13'")

    monkeypatch.setattr(
        validate_compatibility,
        "_verify_python_version_compatibility",
        fail_compat,
    )

    def fail_if_install_called(*_args: object, **_kwargs: object) -> None:
        pytest.fail("_install_dependencies should not be called when Python is incompatible")

    monkeypatch.setattr(
        validate_compatibility,
        "_install_dependencies",
        fail_if_install_called,
    )

    success = validate_compatibility._prepare_venv_and_install(
        venv_path=venv_path,
        python_bin=python_bin,
        ha_ver="2026.6.0",
        ha_ver_to_install="2026.6.0",
        py_ver="3.12",
        reinstall=False,
        test_dependency_versions={},
    )

    assert not success
    assert "VALIDATION_ERROR: Python 3.12 does not satisfy" in capsys.readouterr().out


def test_prepare_venv_and_install_warns_on_stale_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stale dependency markers should emit a warning and reinstall dependencies."""
    venv_path, python_bin = _create_mock_venv(tmp_path)

    monkeypatch.setattr(validate_compatibility, "_ensure_venv", lambda _path, _py: False)
    monkeypatch.setattr(validate_compatibility, "_get_installed_ha_version", lambda _py: "2026.6.0")
    monkeypatch.setattr(
        validate_compatibility,
        "_dependency_marker_requires_reinstall",
        lambda _created, _path, _pins: True,
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_verify_python_version_compatibility",
        lambda _bin, _ha: None,
    )
    install_calls: list[dict[str, object]] = []

    def fake_install(
        _venv: Path,
        _bin: Path,
        _ha: str,
        needs_install: bool,
        _refresh: tuple[str, ...],
        _pins: dict[str, str],
        *,
        py_ver: str,
        reset_before_install: bool = False,
    ) -> None:
        install_calls.append(
            {
                "needs_install": needs_install,
                "py_ver": py_ver,
                "reset_before_install": reset_before_install,
            }
        )

    monkeypatch.setattr(validate_compatibility, "_install_dependencies", fake_install)

    success = validate_compatibility._prepare_venv_and_install(
        venv_path=venv_path,
        python_bin=python_bin,
        ha_ver="2026.6.0",
        ha_ver_to_install="2026.6.0",
        py_ver="3.14",
        reinstall=False,
        test_dependency_versions={"aiodns": "3.2.0"},
    )

    assert success
    captured = capsys.readouterr().out
    assert "STEP_WARNING: Virtual environment at" in captured
    assert "test dependency marker mismatch" in captured
    assert "--reinstall" in captured
    assert len(install_calls) == 1
    assert install_calls[0]["reset_before_install"] is True


@pytest.mark.parametrize(
    (
        "fail_attempts",
        "expected_success",
        "expected_warning",
        "expected_error",
    ),
    [
        (
            1,
            True,
            "STEP_WARNING: Python verification failed for existing virtual environment at",
            None,
        ),
        (2, False, None, "VALIDATION_ERROR: Python 3.12 does not satisfy"),
    ],
)
def test_prepare_venv_and_install_stale_venv_compat_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail_attempts: int,
    expected_success: bool,
    expected_warning: str | None,
    expected_error: str | None,
) -> None:
    """Handle virtual environments failing python compatibility checks before or after reset."""
    venv_path, python_bin = _create_mock_venv(tmp_path)

    monkeypatch.setattr(validate_compatibility, "_ensure_venv", lambda _path, _py: False)
    monkeypatch.setattr(validate_compatibility, "_get_installed_ha_version", lambda _py: "2026.6.0")
    monkeypatch.setattr(
        validate_compatibility,
        "_dependency_marker_requires_reinstall",
        lambda _created, _path, _pins: False,
    )

    reset_calls: list[tuple[Path, str]] = []

    def fake_reset(path: Path, py: str) -> bool:
        reset_calls.append((path, py))
        return True

    monkeypatch.setattr(validate_compatibility, "_reset_venv", fake_reset)

    compat_calls = 0

    def fake_compat(_bin: Path, _ha: str) -> None:
        nonlocal compat_calls
        compat_calls += 1
        if compat_calls <= fail_attempts:
            raise validate_compatibility.PythonVersionIncompatibilityError(
                "Python 3.12 does not satisfy constraint '>=3.14'"
            )

    monkeypatch.setattr(
        validate_compatibility,
        "_verify_python_version_compatibility",
        fake_compat,
    )

    install_called = False

    def fake_install(*_args: object, **_kwargs: object) -> None:
        nonlocal install_called
        if not expected_success:
            pytest.fail(
                "_install_dependencies should not be called when Python remains incompatible"
            )
        install_called = True

    monkeypatch.setattr(validate_compatibility, "_install_dependencies", fake_install)

    success = validate_compatibility._prepare_venv_and_install(
        venv_path=venv_path,
        python_bin=python_bin,
        ha_ver="2026.6.0",
        ha_ver_to_install="2026.6.0",
        py_ver="3.14",
        reinstall=False,
        test_dependency_versions={},
    )

    assert success is expected_success
    assert compat_calls == 2
    assert reset_calls == [(venv_path, "3.14")]
    captured = capsys.readouterr().out
    if expected_warning is not None:
        assert expected_warning in captured
        assert "--reinstall" in captured
        assert install_called
    if expected_error is not None:
        assert expected_error in captured
        assert not install_called


def test_prepare_venv_and_install_generic_verification_error_does_not_reset_venv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Generic verification errors should report failure without resetting existing venv."""
    venv_path, python_bin = _create_mock_venv(tmp_path)

    monkeypatch.setattr(validate_compatibility, "_ensure_venv", lambda _path, _py: False)
    monkeypatch.setattr(validate_compatibility, "_get_installed_ha_version", lambda _py: "2026.6.0")
    monkeypatch.setattr(
        validate_compatibility,
        "_dependency_marker_requires_reinstall",
        lambda _created, _path, _pins: False,
    )

    reset_called = False

    def fail_reset(_path: Path, _py: str) -> bool:
        nonlocal reset_called
        reset_called = True
        return True

    def fail_verify_compat(_bin: Path, _ha: str) -> None:
        raise ValueError("PyPI network timeout")

    monkeypatch.setattr(validate_compatibility, "_reset_venv", fail_reset)
    monkeypatch.setattr(
        validate_compatibility,
        "_verify_python_version_compatibility",
        fail_verify_compat,
    )

    success = validate_compatibility._prepare_venv_and_install(
        venv_path=venv_path,
        python_bin=python_bin,
        ha_ver="2026.6.0",
        ha_ver_to_install="2026.6.0",
        py_ver="3.14",
        reinstall=False,
        test_dependency_versions={},
    )

    assert not success
    assert not reset_called
    assert "VALIDATION_ERROR: PyPI network timeout" in capsys.readouterr().out


def test_run_tests_reports_latest_lookup_error_as_row_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Latest-version lookup failures should be reported as one failed matrix row."""

    def fail_latest_lookup() -> validate_compatibility.LatestMatchedPair:
        raise ValueError("PyPI lookup failed")

    monkeypatch.setattr(
        validate_compatibility,
        "_get_latest_matched_pair",
        fail_latest_lookup,
    )

    success, ha_version = validate_compatibility._run_tests_for_version(
        "latest",
        "latest",
        "3.14",
        False,
    )

    assert not success
    assert ha_version == "latest"
    assert "VALIDATION_ERROR: PyPI lookup failed" in capsys.readouterr().out


def _mock_pypi_responses(
    monkeypatch: pytest.MonkeyPatch,
    ha_payload: str | dict[str, object],
    harness_payload: str | dict[str, object],
    version_payloads: dict[str, str | dict[str, object]] | None = None,
    new_harness_payload: str | dict[str, object] | None = None,
    new_harness_version_payloads: dict[str, str | dict[str, object]] | None = None,
) -> list[str]:
    """Mock PyPI remote fetches for Home Assistant and test harness metadata."""
    responses: dict[str, str] = {
        validate_compatibility._PYPI_HA_JSON_URL: (
            validate_compatibility.orjson.dumps(ha_payload).decode()
            if isinstance(ha_payload, dict)
            else ha_payload
        ),
        validate_compatibility._PYPI_TEST_HARNESS_JSON_URL: (
            validate_compatibility.orjson.dumps(harness_payload).decode()
            if isinstance(harness_payload, dict)
            else harness_payload
        ),
        validate_compatibility._PYPI_NEW_TEST_HARNESS_JSON_URL: (
            validate_compatibility.orjson.dumps(
                new_harness_payload if new_harness_payload is not None else {"releases": {}}
            ).decode()
            if isinstance(new_harness_payload, (dict, type(None)))
            else new_harness_payload
        ),
    }
    if version_payloads:
        for ver, payload in version_payloads.items():
            url = validate_compatibility._PYPI_TEST_HARNESS_VERSION_JSON_URL_TEMPLATE.format(
                version=ver
            )
            responses[url] = (
                validate_compatibility.orjson.dumps(payload).decode()
                if isinstance(payload, dict)
                else payload
            )
    if new_harness_version_payloads:
        for ver, payload in new_harness_version_payloads.items():
            url = validate_compatibility._PYPI_NEW_TEST_HARNESS_VERSION_JSON_URL_TEMPLATE.format(
                version=ver
            )
            responses[url] = (
                validate_compatibility.orjson.dumps(payload).decode()
                if isinstance(payload, dict)
                else payload
            )

    fetched_urls: list[str] = []

    def fake_fetch(url: str) -> str:
        fetched_urls.append(url)
        if url in responses:
            return responses[url]
        raise AssertionError(f"Unexpected URL fetched: {url}")

    monkeypatch.setattr(validate_compatibility, "_fetch_remote_text", fake_fetch)
    return fetched_urls


def test_latest_matched_pair_includes_ha_beta_and_reports_newer_unmatched_ha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The moving gate should follow the newest exact pair and retain the HA edge."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={
            "releases": {
                "2026.7.4": [{"filename": "stable.whl"}],
                "2026.8.0b0": [{"filename": "matched-beta.whl"}],
                "2026.8.0b1": [{"filename": "unmatched-beta.whl"}],
                "2026.9.0b0": [],
                "invalid-version!": [{"filename": "invalid.whl"}],
            }
        },
        harness_payload={
            "info": {"requires_dist": ["homeassistant==2026.8.0b0", "pytest>=8.0"]},
            "releases": {
                "0.13.348": [{"filename": "old.whl"}],
                "0.13.349": [{"filename": "latest.whl"}],
            },
        },
    )

    assert validate_compatibility._get_latest_matched_pair() == {
        "ha_ver": "2026.8.0b0",
        "harness_package": "pytest-homeassistant-custom-component",
        "harness_ver": "0.13.349",
        "absolute_latest_ha_ver": "2026.8.0b1",
    }


def test_latest_matched_pair_fetches_version_specific_metadata_when_root_info_lags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Version-specific metadata must be fetched when root PyPI info version lags."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={
            "releases": {
                "2026.7.4": [{"filename": "stable.whl"}],
                "2026.8.0": [{"filename": "matched.whl"}],
            }
        },
        harness_payload={
            "info": {"version": "0.13.348", "requires_dist": ["homeassistant==2026.7.4"]},
            "releases": {
                "0.13.348": [{"filename": "old.whl"}],
                "0.13.349": [{"filename": "latest.whl"}],
            },
        },
        version_payloads={
            "0.13.349": {
                "info": {"version": "0.13.349", "requires_dist": ["homeassistant==2026.8.0"]}
            }
        },
    )

    assert validate_compatibility._get_latest_matched_pair() == {
        "ha_ver": "2026.8.0",
        "harness_package": "pytest-homeassistant-custom-component",
        "harness_ver": "0.13.349",
        "absolute_latest_ha_ver": "2026.8.0",
    }


def test_yanked_releases_are_excluded_from_latest_and_harness_matching() -> None:
    """Keep a mixed release eligible while rejecting fully yanked releases."""
    releases: dict[str, object] = {
        "2027.1.0b1": [{"yanked": True}],
        "2027.1.0b0": [{"yanked": True}, {"yanked": False}],
    }
    payload = {"releases": releases}
    latest = validate_compatibility._newest_published_version(payload, "homeassistant")
    assert latest == "2027.1.0b0"
    assert not validate_compatibility._ha_release_is_published(releases, "2027.1.0b1")
    assert validate_compatibility._ha_release_is_published(releases, "2027.1.0b0")


def test_published_versions_descending_sorts_semantically_not_lexicographically() -> None:
    """Versions must be sorted by PEP 440 semantics, not lexicographical string ordering."""
    payload = {
        "releases": {
            "0.13.9": [{"filename": "f1.whl"}],
            "0.13.10": [{"filename": "f2.whl"}],
            "0.13.99": [{"filename": "f3.whl"}],
            "0.13.100": [{"filename": "f4.whl"}],
            "0.13.2": [{"filename": "f5.whl"}],
        }
    }
    versions = validate_compatibility._published_versions_descending(
        payload, "pytest-homeassistant-custom-component"
    )
    assert versions == ["0.13.100", "0.13.99", "0.13.10", "0.13.9", "0.13.2"]


def _harness_payload_with_lagging_root(
    root_ha_version: str,
    root_version: str = "0.13.376",
) -> dict[str, object]:
    """Return harness metadata whose root info lags behind its newest release."""
    return {
        "info": {
            "version": root_version,
            "requires_dist": [f"homeassistant=={root_ha_version}"],
        },
        "releases": {
            "0.13.375": [{"filename": "older-harness.whl"}],
            "0.13.376": [{"filename": "newer-harness.whl"}],
        },
    }


def _mock_harness_version_lookup_failure(
    monkeypatch: pytest.MonkeyPatch,
    harness_payload: dict[str, object],
    failed_version: str,
) -> None:
    """Mock a harness index whose version-specific metadata lookup fails."""
    failed_version_url = validate_compatibility._PYPI_TEST_HARNESS_VERSION_JSON_URL_TEMPLATE.format(
        version=failed_version
    )

    def fake_fetch(url: str) -> str:
        if url == validate_compatibility._PYPI_TEST_HARNESS_JSON_URL:
            return validate_compatibility.orjson.dumps(harness_payload).decode()
        if url == failed_version_url:
            raise OSError("transient PyPI failure")
        raise AssertionError(f"Unexpected URL fetched: {url}")

    monkeypatch.setattr(validate_compatibility, "_fetch_remote_text", fake_fetch)


def _assert_matched_pair_lookup_fails(ha_releases: dict[str, object]) -> None:
    """Assert candidate metadata lookup failures surface through the resolver."""
    with pytest.raises(ValueError, match="transient PyPI failure"):
        validate_compatibility._matched_pair_for_package(
            validate_compatibility._LEGACY_TEST_HARNESS_PACKAGE,
            ha_releases,
        )


def test_matched_pair_treats_missing_harness_releases_as_no_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Treat a harness package with no published releases as an ordinary no-match."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={"releases": {"2026.10.4": [{"filename": "ha.whl"}]}},
        harness_payload={"info": {"version": "0.13.375"}, "releases": {}},
    )

    assert (
        validate_compatibility._matched_pair_for_package(
            validate_compatibility._LEGACY_TEST_HARNESS_PACKAGE,
            {"2026.10.4": [{"filename": "ha.whl"}]},
        )
        is None
    )


def test_matched_pair_propagates_malformed_harness_releases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate malformed harness release metadata instead of treating it as no match."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={"releases": {"2026.10.4": [{"filename": "ha.whl"}]}},
        harness_payload='{"info": {"version": "0.13.375"}, "releases": []}',
    )

    with pytest.raises(ValueError, match="has no releases object"):
        validate_compatibility._matched_pair_for_package(
            validate_compatibility._LEGACY_TEST_HARNESS_PACKAGE,
            {"2026.10.4": [{"filename": "ha.whl"}]},
        )


def test_matched_pair_prefers_newest_matching_ha_over_newest_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefer the greatest matching Home Assistant version within the candidate window."""
    ha_releases: dict[str, object] = {
        "2026.9.0": [{"filename": "old-ha.whl"}],
        "2026.10.0": [{"filename": "new-ha.whl"}],
    }
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={"releases": ha_releases},
        harness_payload=_harness_payload_with_lagging_root("2026.9.0"),
        version_payloads={
            "0.13.375": {
                "info": {
                    "version": "0.13.375",
                    "requires_dist": ["homeassistant==2026.10.0"],
                }
            }
        },
    )

    assert validate_compatibility._matched_pair_for_package(
        validate_compatibility._LEGACY_TEST_HARNESS_PACKAGE,
        ha_releases,
    ) == ("2026.10.0", "0.13.375")


def test_matched_pair_stops_after_newest_ha_for_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop scanning once the newest Home Assistant release for the package is matched."""
    ha_releases: dict[str, object] = {"2026.10.4": [{"filename": "ha.whl"}]}
    fetched_urls = _mock_pypi_responses(
        monkeypatch,
        ha_payload={"releases": ha_releases},
        harness_payload=_harness_payload_with_lagging_root("2026.10.4"),
    )

    assert validate_compatibility._matched_pair_for_package(
        validate_compatibility._LEGACY_TEST_HARNESS_PACKAGE,
        ha_releases,
    ) == ("2026.10.4", "0.13.376")
    older_version_url = validate_compatibility._PYPI_TEST_HARNESS_VERSION_JSON_URL_TEMPLATE.format(
        version="0.13.375"
    )
    assert older_version_url not in fetched_urls


def test_matched_pair_ignores_failed_lookup_for_later_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable older candidate must not invalidate an already matched pair."""
    ha_releases: dict[str, object] = {
        "2026.9.0": [{"filename": "old-ha.whl"}],
        "2026.10.0": [{"filename": "new-ha.whl"}],
    }
    _mock_harness_version_lookup_failure(
        monkeypatch,
        _harness_payload_with_lagging_root("2026.9.0"),
        "0.13.375",
    )

    assert validate_compatibility._matched_pair_for_package(
        validate_compatibility._LEGACY_TEST_HARNESS_PACKAGE,
        ha_releases,
    ) == ("2026.9.0", "0.13.376")


def test_matched_pair_surfaces_candidate_lookup_failure_without_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surface candidate lookup failures when no valid pair was found."""
    ha_releases: dict[str, object] = {"2026.8.0": [{"filename": "ha.whl"}]}
    _mock_harness_version_lookup_failure(
        monkeypatch,
        _harness_payload_with_lagging_root("2026.9.0"),
        "0.13.375",
    )

    _assert_matched_pair_lookup_fails(ha_releases)


def test_matched_pair_propagates_candidate_error_before_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not fall back when the newest candidate metadata cannot be fetched."""
    ha_releases: dict[str, object] = {"2026.9.0": [{"filename": "ha.whl"}]}
    _mock_harness_version_lookup_failure(
        monkeypatch,
        _harness_payload_with_lagging_root("2026.9.0", root_version="0.13.375"),
        "0.13.376",
    )

    _assert_matched_pair_lookup_fails(ha_releases)


def test_latest_matched_pair_surfaces_unusable_harness_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surface harness metadata errors instead of reporting publication lag."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={"releases": {"2026.10.4": [{"filename": "ha.whl"}]}},
        harness_payload={
            "info": {
                "version": "0.13.375",
                "requires_dist": ["homeassistant>=2026.10.4"],
            },
            "releases": {"0.13.375": [{"filename": "harness.whl"}]},
        },
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Failed to resolve latest matched harness-backed Home Assistant pair: "
            r".*must pin Home Assistant with one exact version"
        ),
    ):
        validate_compatibility._get_latest_matched_pair()


def test_latest_matched_pair_bounds_per_release_pypi_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded recent candidate window fetches the newest candidates in descending order."""
    fetched_version_urls: list[str] = []

    # 35 releases spanning 0.13.80 through 0.13.114
    harness_releases = {
        f"0.13.{80 + i}": [{"filename": f"harness-{80 + i}.whl"}] for i in range(35)
    }

    def fake_fetch(url: str) -> str:
        if url == validate_compatibility._PYPI_HA_JSON_URL:
            return '{"releases": {"2026.7.0": [{"filename": "ha.whl"}]}}'
        if url == validate_compatibility._PYPI_TEST_HARNESS_JSON_URL:
            return (
                '{"info": {"version": "0.13.80", "requires_dist": ["homeassistant==2026.6.0"]}, '
                f'"releases": {validate_compatibility.orjson.dumps(harness_releases).decode()}}}'
            )
        if "/pytest-homeassistant-custom-component/" in url:
            fetched_version_urls.append(url)
            return '{"info": {"version": "0.13.999", "requires_dist": ["homeassistant==2026.6.0"]}}'
        if url == validate_compatibility._PYPI_NEW_TEST_HARNESS_JSON_URL:
            return '{"releases": {}}'
        raise AssertionError(f"Unexpected URL fetched: {url}")

    monkeypatch.setattr(validate_compatibility, "_fetch_remote_text", fake_fetch)

    with pytest.raises(
        ValueError, match="Failed to resolve latest matched harness-backed Home Assistant pair"
    ):
        validate_compatibility._get_latest_matched_pair()

    assert len(fetched_version_urls) == validate_compatibility._MAX_HARNESS_CANDIDATES
    expected_descending_urls = [
        validate_compatibility._PYPI_TEST_HARNESS_VERSION_JSON_URL_TEMPLATE.format(
            version=f"0.13.{114 - i}"
        )
        for i in range(validate_compatibility._MAX_HARNESS_CANDIDATES)
    ]
    assert fetched_version_urls == expected_descending_urls
    # Ensure older candidates (e.g., 0.13.80 through 0.13.89) were never queried
    for older_version in range(80, 90):
        older_url = validate_compatibility._PYPI_TEST_HARNESS_VERSION_JSON_URL_TEMPLATE.format(
            version=f"0.13.{older_version}"
        )
        assert older_url not in fetched_version_urls


@pytest.mark.parametrize(
    "requirements",
    [
        [],
        ["homeassistant>=2026.8.0b0"],
        ["homeassistant==2026.8.*"],
        ["homeassistant==2026.8.0b0", "HomeAssistant==2026.8.0b0"],
    ],
)
def test_exact_homeassistant_requirement_rejects_non_exact_metadata(
    requirements: list[str],
) -> None:
    """Harness metadata must expose exactly one non-wildcard Home Assistant pin."""
    with pytest.raises(ValueError, match="Home Assistant"):
        validate_compatibility.exact_homeassistant_requirement(
            requirements,
            "test harness",
        )


def test_prepare_latest_pair_reports_harness_lag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A harness delay should be visible while the matched pair remains testable."""
    monkeypatch.setattr(
        validate_compatibility,
        "_get_latest_matched_pair",
        lambda: validate_compatibility.LatestMatchedPair(
            ha_ver="2026.8.0b0",
            harness_package="pytest-homeassistant-custom-component",
            harness_ver="0.13.349",
            absolute_latest_ha_ver="2026.8.0b1",
        ),
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_resolve_test_dependency_versions",
        lambda _ha, _harness: TEST_DEP_VERSIONS,
    )

    assert validate_compatibility._prepare_version_and_deps(
        "latest",
        "latest",
    ) == ("2026.8.0b0", "0.13.349", TEST_DEP_VERSIONS)
    assert "CANARY_LAG: newest Home Assistant 2026.8.0b1" in capsys.readouterr().out


def test_verify_harness_pair_rejects_wrong_target(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The pre-pytest guard should reject a harness pinned to another HA release."""
    monkeypatch.setattr(
        validate_compatibility,
        "_get_installed_harness_pair",
        lambda _python: ("pytest-homeassistant-custom-component", "0.13.349", "2026.8.0b0"),
    )

    assert not validate_compatibility._verify_harness_pair(
        Path("python"),
        "2026.8.0b1",
        "0.13.349",
    )
    output = capsys.readouterr().out
    assert "HARNESS_MISMATCH:" in output
    assert "requires Home Assistant 2026.8.0b0" in output


def test_verify_harness_pair_accepts_exact_target(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The pre-pytest guard should accept an exact installed pair."""
    monkeypatch.setattr(
        validate_compatibility,
        "_get_installed_harness_pair",
        lambda _python: ("pytest-homeassistant-custom-component", "0.13.349", "2026.8.0b0"),
    )

    assert validate_compatibility._verify_harness_pair(
        Path("python"),
        "2026.8.0b0",
        "0.13.349",
    )
    assert (
        "STEP_OK: pytest-homeassistant-custom-component 0.13.349 matches Home Assistant 2026.8.0b0"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("installed_package", "expected_success", "expected_fragments"),
    [
        (
            "pytest-homeassistant",
            True,
            ("STEP_OK: pytest-homeassistant 2026.11.0b6 matches Home Assistant 2026.11.0b6",),
        ),
        (
            "pytest-homeassistant-custom-component",
            False,
            (
                "expected harness package pytest-homeassistant",
                "found pytest-homeassistant-custom-component",
            ),
        ),
    ],
)
def test_verify_harness_pair_requires_new_harness_for_new_home_assistant(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    installed_package: str,
    expected_success: bool,
    expected_fragments: tuple[str, ...],
) -> None:
    """The replacement harness is required for Home Assistant 2026.11 and newer."""
    monkeypatch.setattr(
        validate_compatibility,
        "_get_installed_harness_pair",
        lambda _python: (installed_package, "2026.11.0b6", "2026.11.0b6"),
    )

    assert (
        validate_compatibility._verify_harness_pair(
            Path("python"),
            "2026.11.0b6",
            "2026.11.0b6",
        )
        is expected_success
    )
    output = capsys.readouterr().out
    for fragment in expected_fragments:
        assert fragment in output


def test_verify_harness_pair_accepts_pep440_equivalent_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equivalent normalized versions should not produce harness mismatches."""
    monkeypatch.setattr(
        validate_compatibility,
        "_get_installed_harness_pair",
        lambda _python: (
            "pytest-homeassistant-custom-component",
            "0.13.349.0",
            "2026.08.0b0",
        ),
    )

    assert validate_compatibility._verify_harness_pair(
        Path("python"),
        "2026.8.0b0",
        "0.13.349",
    )


def test_get_installed_harness_pair_reports_probe_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expose probe output when installed harness metadata cannot be inspected."""
    error = subprocess.CalledProcessError(
        1,
        ["uv", "run"],
        output="probe stdout",
        stderr="probe stderr",
    )

    def fail_probe(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(
        validate_compatibility.subprocess,
        "run",
        fail_probe,
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_validate_python_bin",
        lambda path: Path(str(path)),
    )

    with pytest.raises(ValueError, match="could not inspect installed test harness") as raised:
        validate_compatibility._get_installed_harness_pair(Path("python"))

    message = str(raised.value)
    assert "probe stdout" in message
    assert "probe stderr" in message


def test_latest_matched_pair_rejects_unpublished_harness_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A harness pin cannot make an unpublished Home Assistant target valid."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={"releases": {"2026.8.0b0": [{"filename": "beta.whl"}]}},
        harness_payload={
            "info": {"requires_dist": ["homeassistant==2026.8.0b1"]},
            "releases": {"0.13.349": [{"filename": "harness.whl"}]},
        },
    )

    with pytest.raises(
        ValueError, match="Failed to resolve latest matched harness-backed Home Assistant pair"
    ):
        validate_compatibility._get_latest_matched_pair()


def test_latest_matched_pair_falls_back_when_newest_harness_targets_unpublished_ha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The matched pair resolution should skip harnesses targeting unpublished HA releases."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={"releases": {"2026.9.0": [{"filename": "ha.whl"}]}},
        harness_payload={
            "info": {
                "version": "0.13.355",
                "requires_dist": ["homeassistant==2026.9.0"],
            },
            "releases": {
                "0.13.355": [{"filename": "matched.whl"}],
                "0.13.356": [{"filename": "unmatched.whl"}],
            },
        },
        version_payloads={
            "0.13.356": {
                "info": {
                    "version": "0.13.356",
                    "requires_dist": ["homeassistant==2026.9.1"],
                }
            },
        },
    )

    assert validate_compatibility._get_latest_matched_pair() == {
        "ha_ver": "2026.9.0",
        "harness_package": "pytest-homeassistant-custom-component",
        "harness_ver": "0.13.355",
        "absolute_latest_ha_ver": "2026.9.0",
    }


def test_latest_matched_pair_fails_when_expected_harness_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail instead of downgrading when the newest HA harness lookup fails."""

    def fake_fetch(url: str) -> str:
        if url == validate_compatibility._PYPI_HA_JSON_URL:
            return (
                '{"releases": {'
                '"2026.10.4": [{"filename": "stable.whl"}],'
                '"2026.11.0b6": [{"filename": "beta.whl"}]'
                "}}"
            )
        if url == validate_compatibility._PYPI_TEST_HARNESS_JSON_URL:
            return (
                '{"info": {"version": "0.13.375", '
                '"requires_dist": ["homeassistant==2026.10.4"]}, '
                '"releases": {"0.13.375": [{"filename": "legacy.whl"}]}}'
            )
        if url == validate_compatibility._PYPI_NEW_TEST_HARNESS_JSON_URL:
            raise OSError("new harness index unavailable")
        raise AssertionError(f"Unexpected URL fetched: {url}")

    monkeypatch.setattr(validate_compatibility, "_fetch_remote_text", fake_fetch)

    with pytest.raises(
        ValueError,
        match=r"Failed to resolve latest matched.*without downgrading 2026\.11\.0b6",
    ):
        validate_compatibility._get_latest_matched_pair()


def test_latest_matched_pair_treats_missing_new_harness_releases_as_lag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fall back for publication lag, but not for a failed newest-harness lookup."""
    _mock_pypi_responses(
        monkeypatch,
        ha_payload={
            "releases": {
                "2026.10.4": [{"filename": "stable.whl"}],
                "2026.11.0b6": [{"filename": "beta.whl"}],
            }
        },
        harness_payload={
            "info": {
                "version": "0.13.375",
                "requires_dist": ["homeassistant==2026.10.4"],
            },
            "releases": {"0.13.375": [{"filename": "legacy.whl"}]},
        },
        new_harness_payload={"releases": {}},
    )

    assert validate_compatibility._get_latest_matched_pair() == {
        "ha_ver": "2026.10.4",
        "harness_package": "pytest-homeassistant-custom-component",
        "harness_ver": "0.13.375",
        "absolute_latest_ha_ver": "2026.11.0b6",
    }
    assert "STEP_WARNING" not in capsys.readouterr().err


def test_latest_matched_pair_selects_new_harness_for_new_ha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The moving gate should prefer the newer Home Assistant/new harness pair."""
    fetched_urls = _mock_pypi_responses(
        monkeypatch,
        ha_payload={
            "releases": {
                "2026.10.4": [{"filename": "legacy.whl"}],
                "2026.11.0b6": [{"filename": "new.whl"}],
                "2026.11.0": [{"filename": "unmatched.whl"}],
            }
        },
        harness_payload={
            "info": {
                "version": "0.13.375",
                "requires_dist": ["homeassistant==2026.10.4"],
            },
            "releases": {"0.13.375": [{"filename": "legacy-harness.whl"}]},
        },
        new_harness_payload={
            "info": {
                "version": "2026.11.0b5",
                "requires_dist": ["homeassistant==2026.11.0b5"],
            },
            "releases": {"2026.11.0b6": [{"filename": "new-harness.whl"}]},
        },
        new_harness_version_payloads={
            "2026.11.0b6": {
                "info": {
                    "version": "2026.11.0b6",
                    "requires_dist": ["homeassistant==2026.11.0b6"],
                }
            }
        },
    )

    assert validate_compatibility._get_latest_matched_pair() == {
        "ha_ver": "2026.11.0b6",
        "harness_package": "pytest-homeassistant",
        "harness_ver": "2026.11.0b6",
        "absolute_latest_ha_ver": "2026.11.0",
    }
    assert (
        validate_compatibility._PYPI_NEW_TEST_HARNESS_VERSION_JSON_URL_TEMPLATE.format(
            version="2026.11.0b6"
        )
        in fetched_urls
    )


@pytest.mark.parametrize(
    "resolution_flag",
    ["--resolve-harness-package", "--resolve-harness-dependency"],
)
def test_main_resolves_harness_for_ha(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resolution_flag: str,
) -> None:
    """The CLI should expose harness resolution for CI matrix rows."""
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            resolution_flag,
            "2026.11.0",
        ],
    )

    validate_compatibility.main()

    assert capsys.readouterr().out == "pytest-homeassistant\n"


def test_compatibility_pytest_args_skip_current_intents_marker() -> None:
    """Compatibility runs should skip current intent corpus tests."""
    assert validate_compatibility._COMPATIBILITY_PYTEST_ARGS == [
        "--no-cov",
        "-m",
        "not current_intents",
    ]


def test_test_matrix_loads_matrix_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compatibility matrix data should be loaded only when the runtime helper is called."""
    monkeypatch.setattr(
        validate_compatibility,
        "_load_matrix_data",
        lambda: [
            {
                "ha_version": "2026.6.0",
                "harness_version": "0.13.330",
                "python_version": "3.14",
            },
            {
                "ha_version": "latest",
                "harness_version": "latest",
                "python_version": "3.14",
            },
        ],
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_minimum_supported_ha_version",
        lambda: "2026.6.0",
    )

    assert validate_compatibility._test_matrix() == [
        {
            "ha_ver": "2026.6.0",
            "harness_ver": "0.13.330",
            "python_ver": "3.14",
        },
        {
            "ha_ver": "latest",
            "harness_ver": "latest",
            "python_ver": "3.14",
        },
    ]


def test_matrix_supported_range_accepts_transition_checkpoints() -> None:
    """Accept ordered API-transition checkpoints and a moving edge."""
    entries: list[validate_compatibility.CompatibilityConfig] = [
        {"ha_ver": "2024.12.0", "harness_ver": "1.0", "python_ver": "3.12"},
        {"ha_ver": "2025.4.4", "harness_ver": "1.1", "python_ver": "3.13"},
        {"ha_ver": "2026.3.4", "harness_ver": "1.2", "python_ver": "3.14"},
        {"ha_ver": "latest", "harness_ver": "latest", "python_ver": "3.14"},
    ]

    validate_compatibility._validate_matrix_supported_range(entries, "2024.12.0")


def test_matrix_supported_range_compares_minimum_semantically() -> None:
    """Accept equivalent minimum versions with different release formatting."""
    entries: list[validate_compatibility.CompatibilityConfig] = [
        {"ha_ver": "2024.5", "harness_ver": "1.0", "python_ver": "3.12"},
        {"ha_ver": "latest", "harness_ver": "latest", "python_ver": "3.14"},
    ]

    validate_compatibility._validate_matrix_supported_range(entries, "2024.5.0")


def test_repository_matrix_tracks_home_assistant_api_transitions() -> None:
    """Keep fixed rows at compatibility-relevant Home Assistant API boundaries."""
    assert [entry["ha_ver"] for entry in validate_compatibility._test_matrix()] == [
        "2024.12.0",  # Declared minimum and legacy conversation input.
        "2025.2.5",  # Extra system prompt before the chat-log lifecycle.
        "2025.4.4",  # ConversationEntity chat-log lifecycle.
        "2025.10.4",  # Satellite-aware ConversationInput.
        "2026.3.4",  # Dynamic intent subscriptions and Python 3.14.
        "2026.4.4",  # Entity-registry alias helper.
        "2026.10.4",  # Last legacy pytest-homeassistant-custom-component release.
        "2026.11.0",  # First pytest-homeassistant release.
        "latest",
    ]


@pytest.mark.parametrize(
    ("entries", "match"),
    [
        (
            [
                {"ha_ver": "2024.12.1", "harness_ver": "1.0", "python_ver": "3.12"},
                {"ha_ver": "latest", "harness_ver": "latest", "python_ver": "3.14"},
            ],
            "first row must match",
        ),
        (
            [
                {"ha_ver": "2024.12.0", "harness_ver": "1.0", "python_ver": "3.12"},
                {"ha_ver": "2024.12.0", "harness_ver": "1.1", "python_ver": "3.12"},
                {"ha_ver": "latest", "harness_ver": "latest", "python_ver": "3.14"},
            ],
            "duplicate fixed",
        ),
        (
            [
                {"ha_ver": "2024.12.0", "harness_ver": "1.0", "python_ver": "3.12"},
            ],
            "must end with",
        ),
        ([], "must not be empty"),
        (
            [
                {"ha_ver": "2024.12.0", "harness_ver": "1.0", "python_ver": "3.12"},
                {"ha_ver": "2026.3.4", "harness_ver": "1.2", "python_ver": "3.14"},
                {"ha_ver": "2025.4.4", "harness_ver": "1.1", "python_ver": "3.13"},
                {"ha_ver": "latest", "harness_ver": "latest", "python_ver": "3.14"},
            ],
            "must be ordered",
        ),
    ],
)
def test_matrix_supported_range_rejects_invalid_structure(
    entries: list[validate_compatibility.CompatibilityConfig],
    match: str,
) -> None:
    """Reject matrix shapes that cannot provide stable transition assurance."""
    with pytest.raises(ValueError, match=match):
        validate_compatibility._validate_matrix_supported_range(entries, "2024.12.0")


@pytest.mark.parametrize(
    ("field_name", "field_value", "match"),
    [
        ("ha_version", "../2026.6.0", "Invalid ha_version"),
        ("harness_version", "0.13..330", "Invalid harness_version"),
        ("python_version", "3..14", "Invalid python_version"),
    ],
)
def test_test_matrix_validates_version_fields(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    field_value: str,
    match: str,
) -> None:
    """Compatibility matrix version fields should be sanitized before storage."""
    entry: dict[str, object] = {
        "ha_version": "2026.6.0",
        "harness_version": "0.13.330",
        "python_version": "3.14",
        field_name: field_value,
    }
    monkeypatch.setattr(validate_compatibility, "_load_matrix_data", lambda: [entry])

    with pytest.raises(ValueError, match=match):
        validate_compatibility._test_matrix()


def test_test_matrix_requires_latest_pair_to_move_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A moving HA row cannot silently use a fixed or independently moving harness."""
    monkeypatch.setattr(
        validate_compatibility,
        "_load_matrix_data",
        lambda: [
            {
                "ha_version": "latest",
                "harness_version": "0.13.349",
                "python_version": "3.14",
            }
        ],
    )

    with pytest.raises(ValueError, match="must both be 'latest' or both be fixed"):
        validate_compatibility._test_matrix()


def test_main_preserves_duplicate_ha_python_matrix_rows(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compatibility summary should not collapse rows that share HA and Python versions."""
    matrix: list[validate_compatibility.CompatibilityConfig] = [
        {
            "ha_ver": "2026.6.0",
            "harness_ver": "0.13.330",
            "python_ver": "3.14",
        },
        {
            "ha_ver": "2026.6.0",
            "harness_ver": "0.13.330",
            "python_ver": "3.14",
        },
    ]
    calls: list[tuple[str, str, str, bool]] = []

    def fake_run_tests(
        ha_ver: str,
        harness_ver: str,
        py_ver: str,
        reinstall: bool,
    ) -> tuple[bool, str]:
        calls.append((ha_ver, harness_ver, py_ver, reinstall))
        return True, ha_ver

    monkeypatch.setattr(validate_compatibility, "_test_matrix", lambda: matrix)
    monkeypatch.setattr(
        validate_compatibility,
        "resolve_global_uv_path",
        lambda: "/usr/bin/uv",
    )
    monkeypatch.setattr(validate_compatibility.sys, "argv", ["validate_compatibility.py"])
    monkeypatch.setattr(validate_compatibility, "_run_tests_for_version", fake_run_tests)

    validate_compatibility.main()

    output = capsys.readouterr().out
    assert len(calls) == 2
    assert (
        "Matrix row 1: Home Assistant 2026.6.0, harness 0.13.330 (Python 3.14): PASSED"
    ) in output
    assert (
        "Matrix row 2: Home Assistant 2026.6.0, harness 0.13.330 (Python 3.14): PASSED"
    ) in output


def test_main_outputs_required_test_dependency_metadata(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Expose the authoritative compatibility dependency metadata for CI."""
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--required-test-dependency-metadata-json",
        ],
    )

    validate_compatibility.main()

    metadata = validate_compatibility.orjson.loads(capsys.readouterr().out)
    assert "habluetooth" in metadata["homeassistant_constraint_packages"]
    assert metadata == {
        "required_packages": list(validate_compatibility._REQUIRED_TEST_DEPS),
        "homeassistant_constraint_packages": list(validate_compatibility._HA_CONSTRAINED_TEST_DEPS),
        "optional_homeassistant_constraint_packages": list(
            validate_compatibility._OPTIONAL_HA_CONSTRAINED_TEST_DEPS
        ),
        "test_harness_packages": list(validate_compatibility._TEST_HARNESS_PACKAGES),
    }


def test_main_validates_source_matrix(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Expose semantic source-matrix validation as a dedicated CI gate."""
    matrix: list[validate_compatibility.CompatibilityConfig] = [
        {"ha_ver": "2024.12.0", "harness_ver": "0.13.190", "python_ver": "3.12"},
        {"ha_ver": "latest", "harness_ver": "latest", "python_ver": "3.14"},
    ]
    monkeypatch.setattr(validate_compatibility, "_test_matrix", lambda: matrix)
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        ["validate_compatibility.py", "--validate-matrix"],
    )

    validate_compatibility.main()

    assert capsys.readouterr().out == "STEP_OK: compatibility matrix validated (2 rows)\n"


def test_main_matrix_validation_failure_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Make invalid source matrices fail the dedicated CI gate."""

    def reject_matrix() -> list[validate_compatibility.CompatibilityConfig]:
        raise ValueError("matrix is unordered")

    monkeypatch.setattr(
        validate_compatibility,
        "_test_matrix",
        reject_matrix,
    )
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        ["validate_compatibility.py", "--validate-matrix"],
    )

    with pytest.raises(SystemExit) as raised:
        validate_compatibility.main()

    assert raised.value.code == 1
    assert capsys.readouterr().out == "VALIDATION_ERROR: matrix is unordered\n"


@pytest.mark.parametrize(
    ("aiodns_version", "expected"),
    [
        ("3.5.0", ["pycares<5"]),
        ("4.0.0b1", []),
        ("4.0.0", []),
        ("4.0.0.post1", []),
    ],
)
def test_main_outputs_transitive_compatibility_specs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    aiodns_version: str,
    expected: list[str],
) -> None:
    """Expose the local runner's transitive compatibility rules to CI."""
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--transitive-compatibility-specs-json",
            "--aiodns-version",
            aiodns_version,
        ],
    )

    validate_compatibility.main()

    assert validate_compatibility.orjson.loads(capsys.readouterr().out) == expected


def test_main_parse_constraint_spec_success(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Print parsed package spec when package is found in requirements."""
    monkeypatch.setattr(
        validate_compatibility.sys,
        "stdin",
        io.StringIO("home-assistant-intents==2026.6.1\n"),
    )
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--parse-constraint-spec",
            "home-assistant-intents",
        ],
    )

    validate_compatibility.main()
    assert capsys.readouterr().out == "home-assistant-intents==2026.6.1\n"


def test_main_parse_constraint_spec_missing_without_allow_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit with error when package is missing and --allow-missing is not specified."""
    monkeypatch.setattr(
        validate_compatibility.sys,
        "stdin",
        io.StringIO("other-package==1.0.0\n"),
    )
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--parse-constraint-spec",
            "gazetteer-matcher",
        ],
    )

    with pytest.raises(SystemExit) as raised:
        validate_compatibility.main()

    assert raised.value.code == 1
    assert "VALIDATION_ERROR: Could not find 'gazetteer-matcher'" in capsys.readouterr().out


def test_main_parse_constraint_spec_missing_with_allow_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit cleanly with empty output when package is missing and --allow-missing is specified."""
    monkeypatch.setattr(
        validate_compatibility.sys,
        "stdin",
        io.StringIO("other-package==1.0.0\n"),
    )
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--parse-constraint-spec",
            "gazetteer-matcher",
            "--allow-missing",
        ],
    )

    validate_compatibility.main()
    assert capsys.readouterr().out == ""


def test_main_parse_constraint_spec_malformed_with_allow_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit with error when requirements text is malformed even if --allow-missing is specified."""
    monkeypatch.setattr(
        validate_compatibility.sys,
        "stdin",
        io.StringIO("gazetteer-matcher>=1.0.0\n"),
    )
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--parse-constraint-spec",
            "gazetteer-matcher",
            "--allow-missing",
        ],
    )

    with pytest.raises(SystemExit) as raised:
        validate_compatibility.main()

    assert raised.value.code == 1
    assert "VALIDATION_ERROR: Invalid 'gazetteer-matcher' requirement" in capsys.readouterr().out


def test_verify_pair_requires_uv_before_inspection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject pair verification before invoking a global-uv-backed metadata probe."""
    calls: list[tuple[object, ...]] = []

    def missing_global_uv() -> str:
        raise FileNotFoundError(
            2,
            "global uv executable not found outside the active virtual environment",
            "global uv executable",
        )

    monkeypatch.setattr(
        validate_compatibility,
        "resolve_global_uv_path",
        missing_global_uv,
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_verify_harness_pair",
        lambda *args: calls.append(args) or True,
    )
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--verify-pair-python",
            "python",
            "--expected-ha",
            "2026.8.0b0",
            "--expected-harness",
            "0.13.349",
        ],
    )

    with pytest.raises(SystemExit) as raised:
        validate_compatibility.main()

    assert raised.value.code == 1
    assert not calls
    assert "VALIDATION_ERROR: 'global uv executable' not found." in capsys.readouterr().out


def test_parse_requirements_dependency_version_reads_home_assistant_intents() -> None:
    """Home Assistant requirements should define the exact intents corpus version."""
    assert (
        validate_compatibility._parse_requirements_dependency_version(
            "other-package==1.0.0\nhome-assistant-intents==2026.6.1\n",
            "home-assistant-intents",
        )
        == "2026.6.1"
    )


def test_parse_requirements_dependency_version_normalizes_distribution_names() -> None:
    """Requirement package names should match their canonical distribution form."""
    assert (
        validate_compatibility._parse_requirements_dependency_version(
            "home_assistant_intents==2026.6.1 ; python_version >= '3.14'\n",
            "Home.Assistant_Intents",
        )
        == "2026.6.1"
    )


def test_parse_requirements_dependency_version_accepts_pep440_versions() -> None:
    """Allow resolver pins containing PEP 440 epochs, prereleases, and local versions."""
    assert (
        validate_compatibility._parse_requirements_dependency_version(
            "aiodns==1!4.0.0b1+linux.1\n",
            "aiodns",
        )
        == "1!4.0.0b1+linux.1"
    )


def test_parse_requirements_dependency_version_rejects_missing_version_token() -> None:
    """Malformed requirement pins without a version should raise ValueError."""
    with pytest.raises(ValueError, match="expected a version after '=='"):
        validate_compatibility._parse_requirements_dependency_version(
            "home-assistant-intents==\n",
            "home-assistant-intents",
        )


def test_parse_requirements_dependency_version_rejects_malformed_requirement_entry() -> None:
    """Malformed requirement entries for the target package should raise ValueError."""
    with pytest.raises(ValueError, match="malformed requirement entry"):
        validate_compatibility._parse_requirements_dependency_version(
            "home-assistant-intents== ; python_version >= '3.14'\n",
            "home-assistant-intents",
        )


def test_parse_requirements_dependency_version_rejects_non_exact_version_pin() -> None:
    """Non-exact version pins (>=, ==*, etc.) should raise ValueError."""
    with pytest.raises(ValueError, match="expected an exact '==' version pin"):
        validate_compatibility._parse_requirements_dependency_version(
            "home-assistant-intents>=2026.6.1\n",
            "home-assistant-intents",
        )
    with pytest.raises(ValueError, match="expected an exact '==' version pin"):
        validate_compatibility._parse_requirements_dependency_version(
            "home-assistant-intents==2026.6.*\n",
            "home-assistant-intents",
        )


def test_parse_requirements_dependency_version_rejects_invalid_package_name() -> None:
    """Invalid package name queries should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid package_name"):
        validate_compatibility._parse_requirements_dependency_version(
            "home-assistant-intents==2026.6.1\n",
            "invalid$package",
        )


def test_resolve_test_dependency_versions_uses_ha_requirements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compatibility runner should derive dependencies from the tested HA version."""
    monkeypatch.setattr(
        validate_compatibility,
        "_get_home_assistant_intents_version",
        lambda _ha_ver: "2024.12.4",
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_get_hassil_version",
        lambda _ha_ver: "2.0.5",
    )

    def fake_required_version(_ha_ver: str, package: str) -> str:
        if package in ASSIST_RUNTIME_VERSIONS:
            return ASSIST_RUNTIME_VERSIONS[package]
        raise validate_compatibility.PackageConstraintNotFoundError(package)

    monkeypatch.setattr(
        validate_compatibility,
        "_get_required_package_version",
        fake_required_version,
    )

    assert validate_compatibility._resolve_test_dependency_versions(
        "2024.12.0",
        "0.13.190",
    ) == {
        "home-assistant-intents": "2024.12.4",
        "hassil": "2.0.5",
        "pytest-homeassistant-custom-component": "0.13.190",
        **ASSIST_RUNTIME_VERSIONS,
    }


def test_resolve_test_dependency_versions_includes_gazetteer_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compatibility runner should include gazetteer-matcher when present in constraints."""
    versions_with_gazetteer = {
        **ASSIST_RUNTIME_VERSIONS,
        "gazetteer-matcher": "1.0.0",
    }
    monkeypatch.setattr(
        validate_compatibility,
        "_get_home_assistant_intents_version",
        lambda _ha_ver: "2026.8.25",
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_get_hassil_version",
        lambda _ha_ver: "3.12.0",
    )

    def fake_required_version_with_gazetteer(_ha_ver: str, package: str) -> str:
        if package in versions_with_gazetteer:
            return versions_with_gazetteer[package]
        raise validate_compatibility.PackageConstraintNotFoundError(package)

    monkeypatch.setattr(
        validate_compatibility,
        "_get_required_package_version",
        fake_required_version_with_gazetteer,
    )

    assert validate_compatibility._resolve_test_dependency_versions(
        "2026.9.0b0",
        "0.13.358",
    ) == {
        "home-assistant-intents": "2026.8.25",
        "hassil": "3.12.0",
        "pytest-homeassistant-custom-component": "0.13.358",
        **ASSIST_RUNTIME_VERSIONS,
        "gazetteer-matcher": "1.0.0",
    }


def test_resolve_test_dependency_versions_includes_aiohasupervisor_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install the Supervisor client when a Home Assistant release constrains it."""
    versions_with_supervisor = {
        **ASSIST_RUNTIME_VERSIONS,
        "aiohasupervisor": "0.11.0",
    }
    monkeypatch.setattr(
        validate_compatibility,
        "_get_home_assistant_intents_version",
        lambda _ha_ver: "2026.12.0",
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_get_hassil_version",
        lambda _ha_ver: "3.15.0",
    )

    def fake_required_version(_ha_ver: str, package: str) -> str:
        if package in versions_with_supervisor:
            return versions_with_supervisor[package]
        raise validate_compatibility.PackageConstraintNotFoundError(package)

    monkeypatch.setattr(
        validate_compatibility,
        "_get_required_package_version",
        fake_required_version,
    )

    assert validate_compatibility._resolve_test_dependency_versions(
        "2026.12.0b1",
        "2026.12.0",
    ) == {
        "home-assistant-intents": "2026.12.0",
        "hassil": "3.15.0",
        "pytest-homeassistant": "2026.12.0",
        **ASSIST_RUNTIME_VERSIONS,
        "aiohasupervisor": "0.11.0",
    }


def test_resolve_test_dependency_versions_uses_new_harness_for_new_ha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Home Assistant 2026.11 and newer should use pytest-homeassistant."""

    def fake_required_version(_ha_ver: str, package: str) -> str:
        if package in ASSIST_RUNTIME_VERSIONS:
            return ASSIST_RUNTIME_VERSIONS[package]
        raise validate_compatibility.PackageConstraintNotFoundError(package)

    monkeypatch.setattr(
        validate_compatibility,
        "_get_required_package_version",
        fake_required_version,
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_get_home_assistant_intents_version",
        lambda _ha_ver: "2026.11.0",
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_get_hassil_version",
        lambda _ha_ver: "3.14.0",
    )

    assert validate_compatibility._resolve_test_dependency_versions(
        "2026.11.0",
        "2026.11.0",
    ) == {
        "home-assistant-intents": "2026.11.0",
        "hassil": "3.14.0",
        "pytest-homeassistant": "2026.11.0",
        **ASSIST_RUNTIME_VERSIONS,
    }


@pytest.mark.parametrize(
    ("ha_version", "expected_package"),
    [
        ("2024.12.0", "pytest-homeassistant-custom-component"),
        ("2026.10.4", "pytest-homeassistant-custom-component"),
        ("2026.11.0", "pytest-homeassistant"),
    ],
)
def test_test_harness_package_for_ha(
    ha_version: str,
    expected_package: str,
) -> None:
    """The harness package should follow the Home Assistant release transition."""
    assert validate_compatibility._test_harness_package_for_ha(ha_version) == expected_package


def test_get_optional_package_version_handles_missing_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return None when an optional package is not in requirements."""

    def raise_not_found(_ha_ver: str, _pkg: str) -> str:
        raise validate_compatibility.PackageConstraintNotFoundError("not found")

    monkeypatch.setattr(
        validate_compatibility,
        "_get_required_package_version",
        raise_not_found,
    )
    result = validate_compatibility._get_optional_package_version("2024.12.0", "gazetteer-matcher")
    assert result is None


def test_get_optional_package_version_propagates_fetch_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate fetch failures instead of treating them as absent packages."""

    def raise_fetch_error(_ha_ver: str, _pkg: str) -> str:
        raise RuntimeError("Fetch failed from all endpoints")

    monkeypatch.setattr(
        validate_compatibility,
        "_get_required_package_version",
        raise_fetch_error,
    )
    with pytest.raises(RuntimeError, match="Fetch failed from all endpoints"):
        validate_compatibility._get_optional_package_version("2026.9.0b0", "gazetteer-matcher")


def test_get_optional_package_version_propagates_malformed_constraint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate malformed constraint syntax errors instead of treating them as absent packages."""

    def raise_syntax_error(_ha_ver: str, _pkg: str) -> str:
        raise ValueError("Invalid requirement syntax")

    monkeypatch.setattr(
        validate_compatibility,
        "_get_required_package_version",
        raise_syntax_error,
    )
    with pytest.raises(ValueError, match="Invalid requirement syntax"):
        validate_compatibility._get_optional_package_version("2026.9.0b0", "gazetteer-matcher")


def test_verify_python_version_compatibility_satisfied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Satisfied requires-python constraints should complete without error."""
    monkeypatch.setattr(
        validate_compatibility,
        "_fetch_remote_text",
        lambda _url: '{"info": {"requires_python": ">=3.14.0"}}',
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_get_python_interpreter_version",
        lambda _bin: "3.14.2",
    )
    validate_compatibility._verify_python_version_compatibility(Path("python"), "2026.3.0")


def test_verify_python_version_compatibility_violated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incompatible Python interpreter versions should raise ValueError."""
    monkeypatch.setattr(
        validate_compatibility,
        "_fetch_remote_text",
        lambda _url: '{"info": {"requires_python": ">=3.14.2"}}',
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_get_python_interpreter_version",
        lambda _bin: "3.14.0",
    )
    with pytest.raises(ValueError, match="does not satisfy"):
        validate_compatibility._verify_python_version_compatibility(Path("python"), "2026.3.0")


def test_verify_python_version_compatibility_raises_fetch_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fetch or network failures should fail compatibility verification."""

    def fake_fetch(_url: str) -> str:
        raise RuntimeError("DNS resolution disabled in tests")

    monkeypatch.setattr(validate_compatibility, "_fetch_remote_text", fake_fetch)
    with pytest.raises(
        ValueError,
        match="Failed to fetch or verify PyPI requires-python",
    ):
        validate_compatibility._verify_python_version_compatibility(
            Path("python"),
            "2026.3.0",
        )


def test_fetch_home_assistant_package_constraints_cdn_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback to GitHub when CDN fetch fails."""
    calls: list[str] = []

    def fake_fetch(url: str) -> str:
        calls.append(url)
        if "jsdelivr" in url:
            raise OSError("CDN timeout")
        return "fake-package==1.0.0\n"

    monkeypatch.setattr(validate_compatibility, "_fetch_remote_text", fake_fetch)
    result = validate_compatibility._fetch_home_assistant_package_constraints("2026.9.0b0")
    assert result == "fake-package==1.0.0\n"
    assert len(calls) == 2


def test_fetch_home_assistant_package_constraints_raises_on_all_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise RuntimeError when all endpoints fail to fetch constraints."""

    def raise_connection_error(_url: str) -> str:
        raise OSError("Connection refused")

    monkeypatch.setattr(
        validate_compatibility,
        "_fetch_remote_text",
        raise_connection_error,
    )
    with pytest.raises(RuntimeError, match="Failed to fetch Home Assistant package constraints"):
        validate_compatibility._fetch_home_assistant_package_constraints("2026.9.0b0")


def _setup_repo_venv_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    executable: bool = True,
) -> Path:
    """Configure repo root and create a mock virtual environment python binary."""
    python_file = tmp_path / ".venv" / "bin" / "python"
    python_file.parent.mkdir(parents=True)
    python_file.write_text("#!/bin/sh\nexit 0\n")
    python_file.chmod(0o755 if executable else 0o644)
    monkeypatch.setattr(validate_compatibility, "_REPO_ROOT", str(tmp_path))
    return python_file


def _setup_repo_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: Path,
) -> Path:
    """Configure repo root with a virtualenv python symlink pointing to target."""
    repo_dir = tmp_path / "repo"
    symlink_python = repo_dir / ".venv" / "bin" / "python"
    symlink_python.parent.mkdir(parents=True)
    symlink_python.symlink_to(target)
    monkeypatch.setattr(validate_compatibility, "_REPO_ROOT", str(repo_dir))
    return symlink_python


def test_validate_python_bin_accepts_valid_virtualenv_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accept valid Python binary paths located inside the workspace."""
    _setup_repo_venv_python(tmp_path, monkeypatch)
    valid_path = Path(".venv/bin/python")
    assert validate_compatibility._validate_python_bin(valid_path) == valid_path
    assert validate_compatibility._validate_python_bin(str(valid_path)) == valid_path


def test_validate_python_bin_rejects_symlink_to_untrusted_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject virtualenv symlinks pointing to unauthorized target directories."""
    untrusted_python = tmp_path / "untrusted" / "bin" / "python"
    untrusted_python.parent.mkdir(parents=True)
    untrusted_python.write_text("#!/bin/sh\nexit 0\n")
    untrusted_python.chmod(0o755)

    _setup_repo_symlink(tmp_path, monkeypatch, untrusted_python)
    with pytest.raises(ValueError, match="outside permitted toolchain directories"):
        validate_compatibility._validate_python_bin(Path(".venv/bin/python"))


@pytest.mark.parametrize(
    ("invalid_input", "expected_err"),
    [
        (123, "expected a Path or str"),
        (None, "expected a Path or str"),
        ("", "cannot be empty"),
        ("   ", "cannot be empty"),
        ("--version", "cannot start with '-'"),
        (".venv/bin/python;rm", "character ';' is not allowed"),
        ("../../usr/bin/python3", "directory traversal"),
        (".venv/bin/sh", "must be a python executable"),
        (".venv/bin/pytest", "must be a python executable"),
        (".venv/bin/python.exe", "must be a python executable"),
        ("/usr/bin/python3", "escapes allowed repository root"),
    ],
)
def test_validate_python_bin_rejects_unsafe_or_invalid_paths(
    invalid_input: object,
    expected_err: str,
) -> None:
    """Reject invalid types, flags, command injection, path traversal, or escaping paths."""
    with pytest.raises(ValueError, match=expected_err):
        validate_compatibility._validate_python_bin(invalid_input)


def test_validate_python_bin_rejects_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-existent Python binary paths within the repository root."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    monkeypatch.setattr(validate_compatibility, "_REPO_ROOT", str(repo_dir))

    with pytest.raises(ValueError, match="Python executable not found"):
        validate_compatibility._validate_python_bin(Path(".venv/bin/python3"))


@pytest.mark.parametrize(
    ("target_rel_path", "expected_err"),
    [
        (Path("lib") / "python3", r"must reside in a 'bin' directory"),
        (Path("bin") / "not_python", "must be a python executable"),
    ],
)
def test_validate_python_bin_rejects_invalid_target_structure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_rel_path: Path,
    expected_err: str,
) -> None:
    """Reject symlinks pointing to non-bin directories or non-python binaries."""
    target_file = tmp_path / "repo" / target_rel_path
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text("#!/bin/sh\nexit 0\n")
    target_file.chmod(0o755)

    _setup_repo_symlink(tmp_path, monkeypatch, target_file)
    with pytest.raises(ValueError, match=expected_err):
        validate_compatibility._validate_python_bin(Path(".venv/bin/python"))


@pytest.mark.parametrize(
    ("root_env_var", "root_sys_attr"),
    [
        (None, "base_prefix"),
        (None, "prefix"),
        ("UV_PYTHON_INSTALL_DIR", None),
        ("XDG_DATA_HOME", None),
        ("RUNNER_TOOL_CACHE", None),
    ],
)
def test_validate_python_bin_accepts_symlink_to_permitted_target_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_env_var: str | None,
    root_sys_attr: str | None,
) -> None:
    """Accept virtualenv symlinks pointing to authorized toolchain roots."""
    target_root = tmp_path / "toolchain_root"
    target_bin = (
        target_root / "uv" / "python" / "bin"
        if root_env_var == "XDG_DATA_HOME"
        else target_root / "bin"
    )
    target_bin.mkdir(parents=True)
    target_python = target_bin / "python3"
    target_python.write_text("#!/bin/sh\nexit 0\n")
    target_python.chmod(0o755)

    if root_env_var is not None:
        monkeypatch.setenv(root_env_var, str(target_root))
    if root_sys_attr is not None:
        monkeypatch.setattr(validate_compatibility.sys, root_sys_attr, str(target_root))

    _setup_repo_symlink(tmp_path, monkeypatch, target_python)
    valid_path = Path(".venv/bin/python")
    assert validate_compatibility._validate_python_bin(valid_path) == valid_path


def test_validate_python_bin_rejects_non_executable_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject Python binary that lacks execute permission."""
    _setup_repo_venv_python(tmp_path, monkeypatch, executable=False)
    with pytest.raises(ValueError, match="is not executable"):
        validate_compatibility._validate_python_bin(Path(".venv/bin/python"))


def test_validate_python_bin_rejects_broken_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject Python symlinks whose target file does not exist."""
    fake_bin = tmp_path / ".venv" / "bin"
    fake_bin.mkdir(parents=True)
    (fake_bin / "python").symlink_to(tmp_path / "nonexistent" / "python")

    monkeypatch.setattr(validate_compatibility, "_REPO_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="Python executable not found at"):
        validate_compatibility._validate_python_bin(Path(".venv/bin/python"))


@pytest.mark.parametrize(
    ("probe_attr", "expected_err"),
    [
        ("access", r"Resolved Python binary for .* is not executable"),
        ("isfile", "Resolved Python executable not found for"),
    ],
)
def test_validate_python_bin_rejects_invalid_resolved_target_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_attr: str,
    expected_err: str,
) -> None:
    """Reject Python binary when resolved target fails executable or isfile probes."""
    python_file = _setup_repo_venv_python(tmp_path, monkeypatch)
    target_path_str = str(python_file.resolve())
    check_count = 0

    if probe_attr == "access":
        real_access = validate_compatibility.os.access

        def fake_access(path: str | os.PathLike[str] | int, mode: int) -> bool:
            nonlocal check_count
            if str(path) == target_path_str and mode == validate_compatibility.os.X_OK:
                check_count += 1
                return check_count <= 1
            return real_access(path, mode)

        monkeypatch.setattr(validate_compatibility.os, "access", fake_access)
    else:
        real_isfile = validate_compatibility.os.path.isfile

        def fake_isfile(path: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> bool:
            nonlocal check_count
            if str(path) == target_path_str:
                check_count += 1
                return check_count <= 1
            return real_isfile(path)

        monkeypatch.setattr(validate_compatibility.os.path, "isfile", fake_isfile)

    with pytest.raises(ValueError, match=expected_err):
        validate_compatibility._validate_python_bin(Path(".venv/bin/python"))


@pytest.mark.parametrize(
    "run_action",
    [
        "venv",
        "pip",
        "pytest",
        "pyright",
        "ty",
    ],
)
def test_subprocess_commands_set_uv_managed_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_action: str,
) -> None:
    """Ensure subprocess invocations set UV_MANAGED_PYTHON in their environment."""
    captured_env: dict[str, str] = {}

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal captured_env
        if "env" in kwargs and isinstance(kwargs["env"], dict):
            captured_env = kwargs["env"]
        if run_action == "venv":
            venv_path = Path(cmd[6])
            (venv_path / "bin").mkdir(parents=True)
            (venv_path / "bin" / "python").write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(validate_compatibility, "resolve_global_uv_path", lambda: "uv")
    monkeypatch.setattr(validate_compatibility.subprocess, "run", fake_subprocess_run)
    if run_action == "venv":
        assert validate_compatibility._ensure_venv(tmp_path / "test_venv", "3.14")
    elif run_action == "pip":
        validate_compatibility._run_uv_pip_install(
            Path("python"),
            ["homeassistant==2026.6.0"],
            "homeassistant",
        )
    elif run_action == "pytest":
        validate_compatibility._run_pytest(Path("python"), "2026.6.0", ["-k", "test"])
    elif run_action == "pyright":
        python_file = _setup_repo_venv_python(tmp_path, monkeypatch)
        validate_compatibility._run_pyright(python_file, "2026.6.0")
    else:
        python_file = _setup_repo_venv_python(tmp_path, monkeypatch)
        validate_compatibility._run_ty(python_file, "2026.6.0")

    assert captured_env.get("UV_MANAGED_PYTHON") == "1"


def test_main_sets_uv_managed_python(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ensure main entry point sets UV_MANAGED_PYTHON in os.environ."""
    monkeypatch.delenv("UV_MANAGED_PYTHON", raising=False)
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        ["validate_compatibility.py", "--validate-matrix"],
    )
    validate_compatibility.main()
    capsys.readouterr()

    assert validate_compatibility.os.environ.get("UV_MANAGED_PYTHON") == "1"


def test_published_versions_descending_skips_invalid_version_labels() -> None:
    """Releases rejected by _validate_version_label must be skipped without aborting."""
    raw_releases = {"2.0.0": [{}], "2.0.0+local": [{}], "1.0.0": [{}]}
    versions = validate_compatibility._published_versions_descending(
        {"releases": raw_releases}, "homeassistant"
    )
    assert versions == ["2.0.0", "1.0.0"]


@pytest.mark.parametrize(
    ("runner_fn", "expected_tool_cmd", "expected_flag", "log_name"),
    [
        (
            validate_compatibility._run_ty,
            ["ty", "check"],
            "--python",
            "ty check",
        ),
        (
            validate_compatibility._run_pyright,
            ["pyright"],
            "--pythonpath",
            "pyright",
        ),
    ],
)
def test_run_static_type_checkers_invokes_tools_with_correct_args_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runner_fn: Callable[[Path, str], None],
    expected_tool_cmd: list[str],
    expected_flag: str,
    log_name: str,
) -> None:
    """Static type checkers should be invoked with locked dependencies and target python path."""
    python_file = _setup_repo_venv_python(tmp_path, monkeypatch)
    recorded_commands: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_commands.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(
        validate_compatibility,
        "resolve_global_uv_path",
        lambda: "/custom/bin/uv",
    )
    monkeypatch.setattr(validate_compatibility.subprocess, "run", fake_run)
    runner_fn(python_file, "2026.10.0b4")

    assert len(recorded_commands) == 1
    cmd, kwargs = recorded_commands[0]
    assert cmd == [
        "/custom/bin/uv",
        "run",
        "--locked",
        "--no-sync",
        *expected_tool_cmd,
        expected_flag,
        str(python_file),
    ]
    assert kwargs.get("check") is True
    assert kwargs.get("cwd") == str(tmp_path)
    assert kwargs.get("timeout") == validate_compatibility._STATIC_ANALYSIS_TIMEOUT_SECONDS
    env = kwargs.get("env")
    assert isinstance(env, dict)
    assert env.get("UV_MANAGED_PYTHON") == "1"

    out = capsys.readouterr().out
    assert f"STEP_START: uv run {log_name} (Home Assistant 2026.10.0b4)" in out
    assert f"STEP_OK: uv run {log_name} (Home Assistant 2026.10.0b4)" in out


@pytest.mark.parametrize(
    "runner_fn",
    [
        validate_compatibility._run_ty,
        validate_compatibility._run_pyright,
    ],
)
def test_static_type_checkers_reject_invalid_python_binary(
    runner_fn: Callable[[Path, str], None],
) -> None:
    """Reject invalid or missing Python binaries before invoking static analysis."""
    with pytest.raises(ValueError, match="must be a python executable"):
        runner_fn(Path(".venv/bin/nonexistent"), "2026.10.0b4")

    with pytest.raises(ValueError, match="Python executable not found"):
        runner_fn(Path("nonexistent/bin/python"), "2026.10.0b4")


@pytest.mark.parametrize(
    (
        "is_latest",
        "ha_version",
        "harness_version",
        "expect_type_checks",
        "expected_pytest_args",
    ),
    [
        (
            True,
            "2026.10.0b4",
            "0.13.370",
            True,
            validate_compatibility._COMPATIBILITY_PYTEST_ARGS,
        ),
        (
            False,
            "2024.12.0",
            "0.13.190",
            False,
            validate_compatibility._COMPATIBILITY_PYTEST_ARGS,
        ),
    ],
)
def test_verify_and_run_tests_type_checking_and_args_by_matrix_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_latest: bool,
    ha_version: str,
    harness_version: str,
    expect_type_checks: bool,
    expected_pytest_args: Sequence[str],
) -> None:
    """Validate that static type checks and pytest filters match matrix status."""
    pytest_bin = tmp_path / "bin" / "pytest"
    pytest_bin.parent.mkdir(parents=True)
    pytest_bin.write_text("", encoding="utf-8")
    python_bin = tmp_path / "bin" / "python"
    python_bin.write_text("", encoding="utf-8")

    monkeypatch.setattr(
        validate_compatibility,
        "_get_installed_ha_version",
        lambda _p: ha_version,
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_verify_harness_pair",
        lambda *_args: True,
    )

    ty_calls: list[tuple[Path, str]] = []
    pyright_calls: list[tuple[Path, str]] = []
    pytest_calls: list[tuple[Path, str, Sequence[str]]] = []

    monkeypatch.setattr(
        validate_compatibility,
        "_run_ty",
        lambda p, ha: ty_calls.append((p, ha)),
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_run_pyright",
        lambda p, ha: pyright_calls.append((p, ha)),
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_run_pytest",
        lambda p, ha, args: pytest_calls.append((p, ha, args)),
    )

    success, ha_ver = validate_compatibility._verify_and_run_tests(
        python_bin=python_bin,
        pytest_bin=pytest_bin,
        ha_ver_to_install=ha_version,
        harness_ver_to_install=harness_version,
        is_latest=is_latest,
    )

    assert success
    assert ha_ver == ha_version
    if expect_type_checks:
        assert ty_calls == [(python_bin, ha_version)]
        assert pyright_calls == [(python_bin, ha_version)]
    else:
        assert not ty_calls
        assert not pyright_calls
    assert pytest_calls == [(python_bin, ha_version, expected_pytest_args)]


def _setup_verify_pair_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra_flags: Sequence[str] = ("--check-types",),
) -> Path:
    """Set up mocked environment and sys.argv for --verify-pair-python execution."""
    python_file = _setup_repo_venv_python(tmp_path, monkeypatch)
    monkeypatch.setattr(
        validate_compatibility,
        "resolve_global_uv_path",
        lambda: "/mock/bin/uv",
    )
    monkeypatch.setattr(
        validate_compatibility,
        "_verify_harness_pair",
        lambda *_args: True,
    )
    monkeypatch.setattr(
        validate_compatibility.sys,
        "argv",
        [
            "validate_compatibility.py",
            "--verify-pair-python",
            str(python_file),
            "--expected-ha",
            "2026.10.0b4",
            "--expected-harness",
            "0.13.370",
            *extra_flags,
        ],
    )
    return python_file


def test_main_verify_pair_python_with_check_types_runs_pyright(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pair python with --check-types invokes ty and pyright."""
    python_file = _setup_verify_pair_cli(tmp_path, monkeypatch)
    ty_calls: list[tuple[Path, str]] = []
    pyright_calls: list[tuple[Path, str]] = []

    def record_ty(path: Path, ha: str) -> None:
        ty_calls.append((path, ha))

    def record_pyright(path: Path, ha: str) -> None:
        pyright_calls.append((path, ha))

    monkeypatch.setattr(validate_compatibility, "_run_ty", record_ty)
    monkeypatch.setattr(validate_compatibility, "_run_pyright", record_pyright)

    validate_compatibility.main()
    assert ty_calls == [(python_file, "2026.10.0b4")]
    assert pyright_calls == [(python_file, "2026.10.0b4")]


def test_main_verify_pair_python_with_check_types_failure_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit code 1 is reported when static type check fails under --check-types."""
    _setup_verify_pair_cli(tmp_path, monkeypatch)

    def fail_pyright(_p: Path, _ha: str) -> None:
        raise subprocess.CalledProcessError(1, ["pyright"])

    monkeypatch.setattr(validate_compatibility, "_run_ty", lambda _p, _ha: None)
    monkeypatch.setattr(validate_compatibility, "_run_pyright", fail_pyright)

    with pytest.raises(SystemExit) as raised:
        validate_compatibility.main()

    assert raised.value.code == 1
    assert "VALIDATION_ERROR: static type check failed:" in capsys.readouterr().out
