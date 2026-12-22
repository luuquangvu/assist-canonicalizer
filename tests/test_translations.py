"""Tests for translation consistency and key ordering."""

from pathlib import Path

import orjson
import pytest

BASE_DIR = Path(__file__).parent.parent
STRINGS_JSON = BASE_DIR / "custom_components" / "assist_canonicalizer" / "strings.json"
TRANSLATIONS_DIR = BASE_DIR / "custom_components" / "assist_canonicalizer" / "translations"
README_EN = BASE_DIR / "README.md"
README_VI = BASE_DIR / "README.vi.md"


def get_translation_files():
    """Return a list of all translation files."""
    return list(TRANSLATIONS_DIR.glob("*.json"))


def check_dict_order(data, ref, path=""):
    """Recursively check if dictionary keys match the reference order.

    This function performs the following checks:
    1. Verifies that all keys in the reference are present (no missing keys).
    2. Verifies that no extra keys are present in the data.
    3. Verifies that the order of keys exactly matches the reference.
    4. Recursively validates nested dictionaries.
    """
    data_keys = list(data.keys())
    ref_keys = list(ref.keys())

    missing = set(ref_keys) - set(data_keys)
    extra = set(data_keys) - set(ref_keys)

    assert not missing, f"Missing keys at '{path}': {missing}"
    assert not extra, f"Extra keys at '{path}': {extra}"

    assert data_keys == ref_keys, (
        f"Key order mismatch at '{path}'. Expected {ref_keys}, got {data_keys}"
    )

    for key in ref_keys:
        ref_is_dict = isinstance(ref[key], dict)
        data_is_dict = isinstance(data[key], dict)
        assert data_is_dict == ref_is_dict, (
            f"Type mismatch at '{path}.{key}'" if path else f"Type mismatch at '{key}'"
        )
        if ref_is_dict:
            new_path = f"{path}.{key}" if path else key
            check_dict_order(data[key], ref[key], new_path)


@pytest.mark.parametrize("translation_file", get_translation_files(), ids=lambda f: f.name)
def test_translation_key_order(translation_file):
    """Ensure translation file matches strings.json key order exactly.

    This test enforces strict structural and ordering parity. While some
    integrations allow omitting root sections in localizations, Assist Canonicalizer
    requires full alignment to ensure deterministic synchronization and clean diffs.
    """
    with open(STRINGS_JSON, encoding="utf-8") as f:
        reference = orjson.loads(f.read())

    with open(translation_file, encoding="utf-8") as f:
        translation = orjson.loads(f.read())

    check_dict_order(translation, reference)


def test_english_margin_label_describes_dynamic_base_policy() -> None:
    """Keep the stored min_margin key while correcting its user-facing semantics."""
    strings = orjson.loads(STRINGS_JSON.read_bytes())
    english = orjson.loads((TRANSLATIONS_DIR / "en.json").read_bytes())

    assert strings["config"]["step"]["user"]["sections"]["confidence"]["data"]["min_margin"] == (
        "Base Confidence Margin"
    )
    assert strings["options"]["step"]["init"]["sections"]["confidence"]["data"]["min_margin"] == (
        "Base Confidence Margin"
    )
    assert english["config"]["step"]["user"]["sections"]["confidence"]["data"]["min_margin"] == (
        "Base Confidence Margin"
    )


def test_prefer_local_intents_uses_home_assistant_label() -> None:
    """Reference the Home Assistant UI option name instead of the raw config key."""
    strings = orjson.loads(STRINGS_JSON.read_bytes())
    english = orjson.loads((TRANSLATIONS_DIR / "en.json").read_bytes())

    for document in (strings, english):
        for flow, step in (("config", "user"), ("options", "init")):
            description = document[flow]["step"][step]["sections"]["intent_routing"][
                "data_description"
            ]["intent_routing_mode"]
            assert "prefer_local_intents" not in description
            assert '"Prefer handling commands locally"' in description
            assert "Assist pipeline" in description

    for translation_file in get_translation_files():
        assert "prefer_local_intents" not in translation_file.read_text(encoding="utf-8")


def test_readmes_use_home_assistant_ui_terms() -> None:
    """Reference Home Assistant UI labels so users can locate each setting."""
    english = README_EN.read_text(encoding="utf-8")
    vietnamese = README_VI.read_text(encoding="utf-8")

    for readme in (english, vietnamese):
        assert "prefer_local_intents" not in readme

    for label in (
        "Prefer handling commands locally",
        "Assist pipeline",
        "Conversation agent",
        "Devices & services",
        "Add integration",
        "Voice assistants",
        "**Tools** > **Actions**",
    ):
        assert label in english

    for label in (
        "Ưu tiên xử lý lệnh cục bộ",
        "Đường ống Assist",
        "Nhân viên hội thoại",
        "Thiết bị & dịch vụ",
        "Thêm bộ tích hợp",
        "Trợ lý giọng nói",
        "**Công cụ** > **Hành động**",
    ):
        assert label in vietnamese

    assert "tác nhân" not in vietnamese.lower()

    for english_anchor in (
        "(Settings)",
        "(Devices & services)",
        "(Add integration)",
        "(Voice assistants)",
        "(Assist pipeline)",
        "(Conversation agent)",
        "(Prefer handling commands locally)",
        "(Tools > Actions)",
    ):
        assert english_anchor in vietnamese
