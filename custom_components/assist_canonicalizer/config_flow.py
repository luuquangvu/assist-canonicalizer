"""Config flow for Assist Canonicalizer."""

from __future__ import annotations

from collections.abc import Mapping

from homeassistant import config_entries
from homeassistant.components.conversation.agent_manager import get_agent_manager
from homeassistant.components.conversation.const import DATA_COMPONENT, HOME_ASSISTANT_AGENT
from homeassistant.components.conversation.entity import ConversationEntity
from homeassistant.config_entries import ConfigFlowResult
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import SectionConfig, section
from homeassistant.helpers import intent
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
    TextSelectorConfig,
)

from .const import (
    DEFAULT_ENABLE_HOTWORD,
    DEFAULT_HOTWORD,
    DEFAULT_HOTWORD_MIN_CONFIDENCE,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_MARGIN,
    DOMAIN,
    NAME,
    ConfigKey,
    IntentRoutingMode,
)
from .ha_compat import vol
from .intent_routing import agent_belongs_to_entry, is_valid_routing_fallback, routing_intents
from .utils import normalize_hotword_list

_SECTION_CONFIDENCE = "confidence"
_SECTION_INTENT_ROUTING = "intent_routing"
_SECTION_HOTWORD = "hotword"
_CONFIG_SECTION_KEYS = frozenset({_SECTION_CONFIDENCE, _SECTION_INTENT_ROUTING, _SECTION_HOTWORD})
_CONFIG_KEYS = frozenset(key.value for key in ConfigKey)


class AssistCanonicalizerConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Handle the Assist Canonicalizer config flow."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, object] | None = None
    ) -> ConfigFlowResult:
        """Create a single Assist Canonicalizer config entry."""
        if self._async_current_entries():
            return self.async_abort(reason="single_instance_allowed")
        values = _flatten_config_values(user_input) if user_input is not None else None
        errors = _routing_errors(self.hass, None, values or {})
        if values is not None and not errors:
            return self.async_create_entry(title=NAME, data=values)
        return self.async_show_form(
            step_id="user", data_schema=_config_schema(self.hass, values), errors=errors or None
        )

    @staticmethod
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        """Return the options flow."""
        return AssistCanonicalizerOptionsFlow(config_entry)


class AssistCanonicalizerOptionsFlow(config_entries.OptionsFlow):
    """Handle Assist Canonicalizer options."""

    def __init__(self, config_entry: config_entries.ConfigEntry) -> None:
        """Initialize options flow."""
        self._config_entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, object] | None = None
    ) -> ConfigFlowResult:
        """Manage Assist Canonicalizer options."""
        current = {**self._config_entry.data, **self._config_entry.options}
        errors: dict[str, str] = {}
        if user_input is not None:
            submitted = _flatten_config_values(user_input)
            current.update(submitted)
            errors = _routing_errors(self.hass, self._config_entry, current)
            if not errors:
                options = {**self._config_entry.options, **submitted}
                return self.async_create_entry(title="", data=options)
        return self.async_show_form(
            step_id="init",
            data_schema=_config_schema(
                self.hass, current, exclude_agent_id=self._config_entry.entry_id
            ),
            errors=errors or None,
        )


def _flatten_config_values(values: Mapping[str, object]) -> dict[str, object]:
    """Flatten section form values into the stored flat configuration keys."""
    flattened: dict[str, object] = {}
    for key, value in values.items():
        if str(key) in _CONFIG_SECTION_KEYS and isinstance(value, Mapping):
            for nested_key, nested_value in value.items():
                nested_key_value = str(nested_key)
                if nested_key_value in _CONFIG_KEYS:
                    flattened[nested_key_value] = nested_value
    for key, value in values.items():
        key_value = str(key)
        if key_value in _CONFIG_SECTION_KEYS and isinstance(value, Mapping):
            continue
        if key_value in _CONFIG_KEYS:
            flattened[key_value] = value
    return flattened


def _routing_errors(
    hass: HomeAssistant, entry: config_entries.ConfigEntry | None, values: Mapping[str, object]
) -> dict[str, str]:
    """Validate the effective routing selection and fallback together."""
    errors: dict[str, str] = {}
    mode = values.get(ConfigKey.INTENT_ROUTING_MODE, IntentRoutingMode.DISABLED)
    if mode != IntentRoutingMode.DISABLED:
        if not routing_intents(values.get(ConfigKey.INTENT_ROUTING_LIST)):
            errors[ConfigKey.INTENT_ROUTING_LIST.value] = "intent_routing_empty"
        if not is_valid_routing_fallback(hass, entry, values.get(ConfigKey.FALLBACK_AGENT_ID)):
            errors[ConfigKey.FALLBACK_AGENT_ID.value] = "intent_routing_fallback"
    return errors


def _config_schema(
    hass: HomeAssistant,
    defaults: Mapping[str, object] | None = None,
    *,
    exclude_agent_id: str | None = None,
) -> vol.Schema:
    """Return config schema grouped into confidence, routing, and hot word sections."""
    defaults = defaults or {}
    fallback_default = str(defaults.get(ConfigKey.FALLBACK_AGENT_ID, "") or HOME_ASSISTANT_AGENT)
    min_confidence_default = defaults.get(ConfigKey.MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE)
    min_margin_default = defaults.get(ConfigKey.MIN_MARGIN, DEFAULT_MIN_MARGIN)
    routing_mode_default = defaults.get(
        ConfigKey.INTENT_ROUTING_MODE, IntentRoutingMode.DISABLED.value
    )
    allow_exact_match_default = defaults.get(ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH, False)
    raw_hotword = defaults.get(ConfigKey.HOTWORD, DEFAULT_HOTWORD)
    hotword_default = normalize_hotword_list(raw_hotword)
    enable_hotword_default = defaults.get(ConfigKey.ENABLE_HOTWORD, DEFAULT_ENABLE_HOTWORD)
    hotword_min_confidence_default = defaults.get(
        ConfigKey.HOTWORD_MIN_CONFIDENCE,
        DEFAULT_HOTWORD_MIN_CONFIDENCE,
    )
    selected = routing_intents(defaults.get(ConfigKey.INTENT_ROUTING_LIST))
    registered = {handler.intent_type for handler in intent.async_get(hass)}
    section_options = SectionConfig(collapsed=False)
    return vol.Schema(
        {
            vol.Optional(
                ConfigKey.FALLBACK_AGENT_ID.value,
                default=fallback_default,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=[
                        {"value": k, "label": v}
                        for k, v in _fallback_agent_choices(
                            hass, fallback_default, exclude_agent_id
                        ).items()
                    ],
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Optional(
                _SECTION_CONFIDENCE,
                default={
                    ConfigKey.MIN_CONFIDENCE.value: min_confidence_default,
                    ConfigKey.MIN_MARGIN.value: min_margin_default,
                },
            ): section(
                vol.Schema(
                    {
                        vol.Optional(
                            ConfigKey.MIN_CONFIDENCE.value,
                            default=min_confidence_default,
                        ): NumberSelector(
                            NumberSelectorConfig(
                                min=0.0,
                                max=1.0,
                                step=0.01,
                                mode=NumberSelectorMode.BOX,
                            )
                        ),
                        vol.Optional(
                            ConfigKey.MIN_MARGIN.value,
                            default=min_margin_default,
                        ): NumberSelector(
                            NumberSelectorConfig(
                                min=0.0,
                                max=1.0,
                                step=0.01,
                                mode=NumberSelectorMode.BOX,
                            )
                        ),
                    }
                ),
                section_options,
            ),
            vol.Optional(
                _SECTION_INTENT_ROUTING,
                default={
                    ConfigKey.INTENT_ROUTING_MODE.value: routing_mode_default,
                    ConfigKey.INTENT_ROUTING_LIST.value: selected,
                    ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH.value: allow_exact_match_default,
                },
            ): section(
                vol.Schema(
                    {
                        vol.Optional(
                            ConfigKey.INTENT_ROUTING_MODE.value,
                            default=routing_mode_default,
                        ): SelectSelector(
                            SelectSelectorConfig(
                                options=[mode.value for mode in IntentRoutingMode],
                                mode=SelectSelectorMode.DROPDOWN,
                                translation_key=ConfigKey.INTENT_ROUTING_MODE.value,
                            )
                        ),
                        vol.Optional(
                            ConfigKey.INTENT_ROUTING_LIST.value,
                            default=selected,
                        ): SelectSelector(
                            SelectSelectorConfig(
                                options=[
                                    {
                                        "value": name,
                                        "label": (
                                            name if name in registered else f"{name} (Unavailable)"
                                        ),
                                    }
                                    for name in sorted(registered.union(selected), key=str.casefold)
                                ],
                                mode=SelectSelectorMode.DROPDOWN,
                                multiple=True,
                            )
                        ),
                        vol.Optional(
                            ConfigKey.INTENT_ROUTING_ALLOW_EXACT_MATCH.value,
                            default=allow_exact_match_default,
                        ): BooleanSelector(),
                    }
                ),
                section_options,
            ),
            vol.Optional(
                _SECTION_HOTWORD,
                default={
                    ConfigKey.ENABLE_HOTWORD.value: enable_hotword_default,
                    ConfigKey.HOTWORD.value: hotword_default,
                    ConfigKey.HOTWORD_MIN_CONFIDENCE.value: hotword_min_confidence_default,
                },
            ): section(
                vol.Schema(
                    {
                        vol.Optional(
                            ConfigKey.ENABLE_HOTWORD.value,
                            default=enable_hotword_default,
                        ): BooleanSelector(),
                        vol.Optional(
                            ConfigKey.HOTWORD.value,
                            default=hotword_default,
                        ): TextSelector(TextSelectorConfig(multiple=True)),
                        vol.Optional(
                            ConfigKey.HOTWORD_MIN_CONFIDENCE.value,
                            default=hotword_min_confidence_default,
                        ): NumberSelector(
                            NumberSelectorConfig(
                                min=0.0,
                                max=1.0,
                                step=0.01,
                                mode=NumberSelectorMode.BOX,
                            )
                        ),
                    }
                ),
                section_options,
            ),
        },
        extra=vol.ALLOW_EXTRA,
    )


def _fallback_agent_choices(
    hass: HomeAssistant,
    current_agent_id: str,
    exclude_agent_id: str | None,
) -> dict[str, str]:
    """Return fallback agent IDs mapped to display labels for config forms."""
    choices: dict[str, str] = {}
    choices |= _available_fallback_agents(hass, exclude_agent_id)
    if (
        current_agent_id
        and current_agent_id != exclude_agent_id
        and current_agent_id not in choices
    ):
        choices[current_agent_id] = f"Unavailable agent ({current_agent_id})"
    return choices


def _entity_is_excluded(entity: object, agent_id: str, exclude_agent_id: str | None) -> bool:
    """Return whether a conversation entity belongs to the canonicalizer entry."""
    return exclude_agent_id is not None and (
        agent_id == exclude_agent_id or agent_belongs_to_entry(entity, exclude_agent_id)
    )


def _conversation_entity_agents(
    hass: HomeAssistant,
    exclude_agent_id: str | None,
) -> dict[str, str]:
    """Return eligible conversation entity IDs and display labels."""
    agents: dict[str, str] = {}
    hass_data = getattr(hass, "data", {})
    if not isinstance(hass_data, Mapping):
        return agents
    entity_component = hass_data.get(DATA_COMPONENT)
    if entity_component is None:
        return agents
    for entity in entity_component.entities:
        agent_id = getattr(entity, "entity_id", None)
        if (
            not isinstance(agent_id, str)
            or not agent_id
            or _entity_is_excluded(entity, agent_id, exclude_agent_id)
        ):
            continue
        states = getattr(hass, "states", None)
        get_state = getattr(states, "get", None)
        state = get_state(agent_id) if callable(get_state) else None
        agent_name = getattr(state, "name", None) or getattr(entity, "name", None)
        agents[agent_id] = str(agent_name) if agent_name else agent_id
    return agents


def _managed_fallback_agents(hass: HomeAssistant, exclude_agent_id: str | None) -> dict[str, str]:
    """Return eligible non-entity agents registered with the agent manager."""
    agents: dict[str, str] = {}
    manager = get_agent_manager(hass)
    for agent_info in manager.async_get_agent_info():
        agent_id = getattr(agent_info, "id", None)
        if not isinstance(agent_id, str) or not agent_id or agent_id == exclude_agent_id:
            continue
        if hasattr(manager, "async_get_agent"):
            agent = manager.async_get_agent(agent_id)
            if agent is not None and isinstance(agent, ConversationEntity):
                continue
        agent_name = getattr(agent_info, "name", None)
        agents[agent_id] = str(agent_name) if agent_name else agent_id
    return agents


def _available_fallback_agents(hass: HomeAssistant, exclude_agent_id: str | None) -> dict[str, str]:
    """Return fallback agent IDs and labels sorted by display name."""
    agents = _conversation_entity_agents(hass, exclude_agent_id)
    agents.update(_managed_fallback_agents(hass, exclude_agent_id))
    return dict(sorted(agents.items(), key=lambda item: item[1].casefold()))
