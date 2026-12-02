"""Unit tests for the interactive setup and reconfigure flow."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from music_assistant_models.config_entries import ConfigEntry, ConfigValueType

from album_audiobooks.constants import (
    CONF_ALBUM_URIS,
    CONF_PLAYLIST_NAME,
    CONF_SOURCE_PROVIDER,
    DEFAULT_ALBUM_URIS,
    DEFAULT_PLAYLIST_NAME,
    DEFAULT_SOURCE_PROVIDER,
    DOMAIN,
)
from album_audiobooks.setup_flow import SETUP_ENTRIES, run_setup
from music_assistant.models.setup_flow import SetupFlowContext, SetupFlowError, SetupSession
from tests import REPOSITORY
from tests.fakes import api_serialization

Submission = dict[str, ConfigValueType]


class ScriptedSession:
    """Session double that answers each form with the next scripted submission."""

    def __init__(
        self,
        submissions: list[Submission],
        setup_data: dict[str, Any] | None = None,
        finish_effects: list[Exception | None] | None = None,
    ) -> None:
        """Store the scripted answers and the context's prefill data."""
        self.mass = MagicMock()
        self.mass.get_provider.return_value = None
        self.context = SetupFlowContext(
            kind="reconfigure" if setup_data else "setup",
            reason="user",
            domain=DOMAIN,
            setup_data=setup_data or {},
        )
        self._submissions = list(submissions)
        self._finish_effects = list(finish_effects or [])
        self.form_calls: list[dict[str, Any]] = []
        self.finish_calls: list[Submission] = []

    async def form(
        self,
        entries: list[ConfigEntry],
        step_id: str = "user",
        errors: dict[str, str] | None = None,
        last_step: bool | None = None,  # noqa: FBT001
    ) -> Submission:
        """Record the shown form and return the next scripted submission."""
        self.form_calls.append(
            {"entries": entries, "step_id": step_id, "errors": errors, "last_step": last_step}
        )
        return self._submissions.pop(0)

    async def finish(self, values: Submission) -> dict[str, str]:
        """Record the finished values, raising the next scripted effect if it is an error."""
        self.finish_calls.append(dict(values))
        effect = self._finish_effects.pop(0) if self._finish_effects else None
        if effect is not None:
            raise effect
        return {}


async def _run(session: ScriptedSession) -> None:
    await run_setup(cast("SetupSession", session))


def _values(entries: list[ConfigEntry]) -> dict[str, ConfigValueType]:
    return {entry.key: entry.value for entry in entries}


def test_entries_cover_exactly_the_source_bindings() -> None:
    """The flow collects the source bindings and nothing from the runtime settings."""
    assert [entry.key for entry in SETUP_ENTRIES] == [
        CONF_PLAYLIST_NAME,
        CONF_ALBUM_URIS,
        CONF_SOURCE_PROVIDER,
    ]
    assert all(not entry.required for entry in SETUP_ENTRIES)


def test_playlist_default_is_the_english_media_type_name() -> None:
    """The playlist field defaults to the name Music Assistant gives the media type."""
    entry = next(entry for entry in SETUP_ENTRIES if entry.key == CONF_PLAYLIST_NAME)
    assert entry.default_value == "Audiobooks"


async def test_initial_setup_defaults_and_empty_playlist_finishes() -> None:
    """A fresh setup offers the defaults and finishes with the submitted values."""
    submitted: Submission = {
        CONF_PLAYLIST_NAME: DEFAULT_PLAYLIST_NAME,
        CONF_ALBUM_URIS: DEFAULT_ALBUM_URIS,
        CONF_SOURCE_PROVIDER: DEFAULT_SOURCE_PROVIDER,
    }
    session = ScriptedSession([submitted])
    await _run(session)

    assert len(session.form_calls) == 1
    call = session.form_calls[0]
    assert call["step_id"] == "user"
    assert call["last_step"] is True
    assert call["errors"] is None
    assert _values(call["entries"]) == submitted
    assert session.finish_calls == [submitted]


@pytest.mark.parametrize("cleared", ["", None])
async def test_reconfigure_prefills_existing_and_allows_clearing_fields(
    cleared: str | None,
) -> None:
    """Reconfiguring shows the saved bindings and lets the user clear the playlist."""
    saved = {
        CONF_PLAYLIST_NAME: "Kinder",
        CONF_ALBUM_URIS: "tidal--a://album/1",
        CONF_SOURCE_PROVIDER: "tidal--a",
    }
    submitted: Submission = {**saved, CONF_PLAYLIST_NAME: cleared}
    session = ScriptedSession([submitted], setup_data=saved)
    await _run(session)

    assert _values(session.form_calls[0]["entries"]) == saved
    assert session.finish_calls == [submitted]


async def test_invalid_album_uris_reprompts_with_field_error() -> None:
    """Invalid album URIs re-show the form with a field error, then a valid entry finishes."""
    bad: Submission = {
        CONF_PLAYLIST_NAME: "",
        CONF_ALBUM_URIS: "bad-uri",
        CONF_SOURCE_PROVIDER: "",
    }
    good: Submission = {**bad, CONF_ALBUM_URIS: "tidal--a://album/1"}
    session = ScriptedSession([bad, good])
    await _run(session)

    assert [call["errors"] for call in session.form_calls] == [
        None,
        {CONF_ALBUM_URIS: "invalid_album_uris"},
    ]
    assert _values(session.form_calls[1]["entries"])[CONF_ALBUM_URIS] == "bad-uri"
    assert session.finish_calls == [good]


async def test_finish_setup_flow_error_reprompts_with_base_error() -> None:
    """A failed finish re-shows the form with the error's translation key as base error."""
    submitted: Submission = {
        CONF_PLAYLIST_NAME: "Kinder",
        CONF_ALBUM_URIS: "",
        CONF_SOURCE_PROVIDER: "",
    }
    session = ScriptedSession(
        [submitted, submitted],
        finish_effects=[SetupFlowError("reload failed", translation_key="reload_failed")],
    )
    await _run(session)

    assert [call["errors"] for call in session.form_calls] == [None, {"base": "reload_failed"}]
    assert session.finish_calls == [submitted, submitted]


async def test_repeated_finish_failure_without_key_reprompts_with_reload_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failure without translation key shows the reload_failed slug and logs the message."""
    submitted: Submission = {
        CONF_PLAYLIST_NAME: "Kinder",
        CONF_ALBUM_URIS: "",
        CONF_SOURCE_PROVIDER: "",
    }
    session = ScriptedSession(
        [submitted, submitted, submitted],
        finish_effects=[
            SetupFlowError("Provider failed to load: disk full"),
            SetupFlowError("Provider failed to load: disk still full"),
        ],
    )
    await _run(session)

    assert [call["errors"] for call in session.form_calls] == [
        None,
        {"base": "reload_failed"},
        {"base": "reload_failed"},
    ]
    assert session.finish_calls == [submitted, submitted, submitted]
    messages = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any("disk full" in message for message in messages)
    assert any("disk still full" in message for message in messages)


@pytest.mark.parametrize("locale", ["en", "de"])
async def test_form_shows_the_strings_json_texts_on_2_10_14(locale: str) -> None:
    """The served form carries the English texts although 2.10.14 never loads strings.json."""
    strings = json.loads((REPOSITORY / DOMAIN / "strings.json").read_text(encoding="utf-8"))
    submitted: Submission = {
        CONF_PLAYLIST_NAME: DEFAULT_PLAYLIST_NAME,
        CONF_ALBUM_URIS: DEFAULT_ALBUM_URIS,
        CONF_SOURCE_PROVIDER: DEFAULT_SOURCE_PROVIDER,
    }
    session = ScriptedSession([submitted])
    await _run(session)

    async with api_serialization(locale):
        # SetupSession._prepare_entries stamps the owner before the step is served.
        served = [
            replace(entry, translation_owner=f"provider.{DOMAIN}").to_dict()
            for entry in session.form_calls[0]["entries"]
        ]
    assert [(entry["key"], entry["label"], entry["description"]) for entry in served] == [
        (
            key,
            strings["config_entries"][key]["label"],
            strings["config_entries"][key]["description"],
        )
        for key in (CONF_PLAYLIST_NAME, CONF_ALBUM_URIS, CONF_SOURCE_PROVIDER)
    ]
