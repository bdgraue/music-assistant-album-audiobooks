"""Interactive setup and reconfigure flow collecting the source bindings."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from music_assistant_models.config_entries import ConfigEntry
from music_assistant_models.enums import ConfigEntryType

from music_assistant.models.setup_flow import SetupFlowError

from .catalog import parse_album_uri_list
from .constants import (
    CONF_ALBUM_URIS,
    CONF_PLAYLIST_NAME,
    CONF_SOURCE_PROVIDER,
    DEFAULT_ALBUM_URIS,
    DEFAULT_PLAYLIST_NAME,
    DEFAULT_SOURCE_PROVIDER,
)
from .texts import with_texts

if TYPE_CHECKING:
    from music_assistant.models.setup_flow import SetupSession

LOGGER: Final = logging.getLogger(__name__)
# The form's errors carry translation slugs (models/setup_flow.py SetupSession.form), never a
# message; this one is shown when the failure has no slug of its own.
_RELOAD_FAILED: Final = "reload_failed"
# Every field is optional: an empty playlist name means "no playlist source", so clearing
# a field must remain submittable.
SETUP_ENTRIES: tuple[ConfigEntry, ...] = tuple(
    with_texts(entry)
    for entry in (
        ConfigEntry(
            key=CONF_PLAYLIST_NAME,
            type=ConfigEntryType.STRING,
            required=False,
            default_value=DEFAULT_PLAYLIST_NAME,
        ),
        ConfigEntry(
            key=CONF_ALBUM_URIS,
            type=ConfigEntryType.STRING,
            required=False,
            default_value=DEFAULT_ALBUM_URIS,
        ),
        ConfigEntry(
            key=CONF_SOURCE_PROVIDER,
            type=ConfigEntryType.STRING,
            required=False,
            default_value=DEFAULT_SOURCE_PROVIDER,
        ),
    )
)


async def run_setup(session: SetupSession) -> None:
    """Run the setup flow: collect the source bindings and create or reload the provider."""
    errors: dict[str, str] | None = None
    setup_data = dict(session.context.setup_data)
    while True:
        entries = [
            replace(entry, value=setup_data.get(entry.key, entry.default_value))
            for entry in SETUP_ENTRIES
        ]
        submitted = await session.form(entries, step_id="user", errors=errors, last_step=True)
        setup_data.update(submitted)
        try:
            await parse_album_uri_list(session.mass, str(setup_data.get(CONF_ALBUM_URIS) or ""))
        except ValueError:
            errors = {CONF_ALBUM_URIS: "invalid_album_uris"}
            continue
        try:
            await session.finish(setup_data)
        except SetupFlowError as err:
            LOGGER.warning("Finishing the setup failed: %s", err)
            errors = {"base": err.translation_key or _RELOAD_FAILED}
        else:
            return
