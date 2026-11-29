"""English config entry texts from strings.json, attached to the entries in code."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ConfigEntry


def _member(texts: object, name: str, where: str) -> object:
    """Return ``texts[name]``; ``where`` is the dotted path of ``texts``, empty for the root."""
    if not isinstance(texts, dict):
        raise TypeError(f"strings.json {where or 'root'} must be a JSON object")
    if name not in texts:
        raise KeyError(f"strings.json has no {f'{where}.{name}' if where else name}")
    return texts[name]


def _text(texts: object, name: str, where: str) -> str:
    value = _member(texts, name, where)
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"strings.json {where}.{name} must be a non-empty string")
    return value


# 2.10.14 resolves entry texts only from its own compiled translations
# (controllers/translations/__init__.py), never from a mounted provider's strings.json, and
# keeps an entry's in-code label where nothing resolves. The provider is imported in MA's
# import thread (helpers/util.py import_module_in_thread), so reading the file here does not
# block the event loop.
_CONFIG_ENTRY_TEXTS: Final = _member(
    json.loads(Path(__file__).with_name("strings.json").read_text(encoding="utf-8")),
    "config_entries",
    "",
)


def with_texts(entry: ConfigEntry) -> ConfigEntry:
    """
    Return a copy of ``entry`` carrying its label, description and option titles.

    :param entry: Config entry whose texts are looked up by its key in ``strings.json``.
    :raises KeyError: If a text of ``entry`` is missing.
    :raises TypeError: If a text is not a non-empty string or an option value not a string.
    """
    where = f"config_entries.{entry.key}"
    texts = _member(_CONFIG_ENTRY_TEXTS, entry.key, "config_entries")
    options = []
    for option in entry.options:
        if not isinstance(option.value, str):
            raise TypeError(f"{where} option value must be a string, got {option.value!r}")
        title = _text(_member(texts, "options", where), option.value, f"{where}.options")
        options.append(replace(option, title=title))
    return replace(
        entry,
        label=_text(texts, "label", where),
        description=_text(texts, "description", where),
        options=options,
    )
