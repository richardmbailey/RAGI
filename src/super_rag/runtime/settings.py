"""Configured-versus-effective runtime-setting resolution."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SettingState(StrEnum):
    configured = "configured"
    effective = "effective"
    disabled = "disabled"
    inapplicable = "inapplicable"
    ignored = "ignored"


class SettingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)
    default: Any = None
    safety_critical: bool = False
    applicable_routes: frozenset[str] = frozenset({"rag"})
    enabled: bool = True


class RuntimeSetting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)
    configured_value: Any = None
    effective_value: Any = None
    state: SettingState
    safety_critical: bool = False
    reason: str = Field(min_length=1, max_length=1_000)


class EffectiveConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    route: str = Field(min_length=1, max_length=100)
    settings: tuple[RuntimeSetting, ...]

    @model_validator(mode="after")
    def _names_are_unique(self) -> EffectiveConfiguration:
        names = [setting.name for setting in self.settings]
        if len(names) != len(set(names)):
            raise ValueError("effective configuration contains duplicate setting names")
        return self

    def get(self, name: str) -> RuntimeSetting:
        for setting in self.settings:
            if setting.name == name:
                return setting
        raise KeyError(name)


class UnsupportedSettingError(ValueError):
    """Raised when a configured safety control has no authoritative consumer."""


def resolve_settings(
    *,
    specs: tuple[SettingSpec, ...] | list[SettingSpec],
    configured: dict[str, Any],
    route: str,
    safety_critical_names: frozenset[str] = frozenset(),
) -> EffectiveConfiguration:
    specs_by_name = {spec.name: spec for spec in specs}
    if len(specs_by_name) != len(specs):
        raise ValueError("setting specifications must have unique names")
    unknown = sorted(set(configured) - set(specs_by_name))
    ignored_critical = [
        name
        for name in unknown
        if name in safety_critical_names or name.startswith(("safety.", "security."))
    ]
    if ignored_critical:
        raise UnsupportedSettingError(
            f"safety-critical settings have no authoritative consumer: {ignored_critical}"
        )

    resolved: list[RuntimeSetting] = []
    for spec in sorted(specs, key=lambda item: item.name):
        was_configured = spec.name in configured
        configured_value = configured.get(spec.name)
        effective_value = configured_value if was_configured else spec.default
        if not spec.enabled:
            if was_configured and spec.safety_critical:
                raise UnsupportedSettingError(
                    f"safety-critical setting {spec.name!r} is configured but disabled"
                )
            state = SettingState.disabled
            effective_value = None
            reason = "The setting is disabled by the active runtime profile."
        elif route not in spec.applicable_routes:
            if was_configured and spec.safety_critical:
                raise UnsupportedSettingError(
                    f"safety-critical setting {spec.name!r} is configured but inapplicable"
                )
            state = SettingState.inapplicable
            effective_value = None
            reason = f"The setting does not apply to route {route!r}."
        elif was_configured:
            state = SettingState.effective
            reason = "The configured value is consumed by the authoritative runtime."
        else:
            state = SettingState.configured
            reason = "The runtime is using the declared default value."
        resolved.append(
            RuntimeSetting(
                name=spec.name,
                configured_value=configured_value,
                effective_value=effective_value,
                state=state,
                safety_critical=spec.safety_critical,
                reason=reason,
            )
        )
    for name in unknown:
        resolved.append(
            RuntimeSetting(
                name=name,
                configured_value=configured[name],
                effective_value=None,
                state=SettingState.ignored,
                safety_critical=False,
                reason="The runtime does not recognise this non-safety setting.",
            )
        )
    return EffectiveConfiguration(route=route, settings=tuple(resolved))


__all__ = [
    "EffectiveConfiguration",
    "RuntimeSetting",
    "SettingSpec",
    "SettingState",
    "UnsupportedSettingError",
    "resolve_settings",
]
