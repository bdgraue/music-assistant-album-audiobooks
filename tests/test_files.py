"""Checks of the provider's files that need no server; the catalog refuses a release that fails them."""

import ast
import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from music_assistant_models.provider import ProviderManifest

from music_assistant import providers
from tests import DOMAIN, REPOSITORY

# Where the community catalog and the server take the provider from: a folder named after its
# domain, provider, or providers/<domain> in a repository with several providers
FOLDERS = (REPOSITORY / DOMAIN, REPOSITORY / "provider", REPOSITORY / "providers" / DOMAIN)
FOUND = [path for path in FOLDERS if (path / "manifest.json").is_file()]
PROVIDER = FOUND[0] if FOUND else FOLDERS[0]
# A package name with optional extras and version specifiers, as the server installs them
REQUIREMENT = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._, -]+\])?"
    r"(\s*(==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]+"
    r"(\s*,\s*(==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]+)*)?"
)
MAX_ICON_BYTES = 5 * 1024
SERVER_TRANSLATIONS = Path(providers.__file__).parents[1] / "translations"
SVG = "{http://www.w3.org/2000/svg}"


def test_one_provider_folder() -> None:
    """The provider is in one folder the catalog takes it from; its manifest and the CI agree."""
    found = [path.relative_to(REPOSITORY).as_posix() for path in FOUND]
    assert len(found) == 1, (
        f"expected the provider in one of {DOMAIN}, provider or providers/{DOMAIN}, found {found}"
    )
    folder = found[0]
    assert _manifest()["domain"] == DOMAIN
    ci = (REPOSITORY / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f"folder: {folder}\n" in ci, "the folder in ci.yml is not the provider folder"


def test_domain_is_free() -> None:
    """The server has no provider of its own with this domain."""
    builtin = Path(providers.__file__).parent / DOMAIN
    assert not builtin.exists(), f"the server already has a provider named {DOMAIN}"


async def test_manifest_is_valid() -> None:
    """The manifest is plain JSON that the server parses."""
    manifest = await ProviderManifest.parse(str(PROVIDER / "manifest.json"))
    assert manifest.name.strip()
    assert manifest.description.strip()
    assert manifest.codeowners


async def test_manifest_links_the_readme_of_its_repository() -> None:
    """The manifest names the README of this repository as the documentation of the provider."""
    manifest = await ProviderManifest.parse(str(PROVIDER / "manifest.json"))
    assert (
        manifest.documentation
        == "https://github.com/bdgraue/music-assistant-album-audiobooks#readme"
    )


async def test_manifest_audiobook_flags() -> None:
    """The manifest declares multi-instance audiobook support without third-party packages."""
    manifest = await ProviderManifest.parse(str(PROVIDER / "manifest.json"))
    assert manifest.multi_instance is True
    assert manifest.requirements == []
    assert manifest.domain == "album_audiobooks"
    assert "audiobook" in _manifest().get("provides", [])


def test_requirements_are_package_names() -> None:
    """Each requirement is a package name with version specifiers: no URL, marker or option."""
    for requirement in _manifest().get("requirements", []):
        assert requirement.isprintable(), requirement
        assert REQUIREMENT.fullmatch(requirement), requirement


def test_texts_are_valid() -> None:
    """The texts are plain JSON, translated only into languages the server has."""
    texts = _keys(_read_json(PROVIDER / "strings.json"))
    # strings.json holds the English texts; the server ignores a translations/en.json
    languages = {path.stem for path in SERVER_TRANSLATIONS.glob("*.json")} - {"en"}
    for path in (PROVIDER / "translations").glob("*.json"):
        assert path.stem in languages, f"the server has no translations into {path.stem}"
        extra = _keys(_read_json(path)) - texts
        assert not extra, f"{path.name} has texts that strings.json does not have: {extra}"


def test_every_config_key_has_strings() -> None:
    """Config keys, rewind options, error codes, manifest and setup step have both languages."""
    constants = importlib.import_module("album_audiobooks.constants")
    setup_keys: frozenset[str] = constants.SETUP_CONFIG_KEYS
    runtime_keys: frozenset[str] = constants.RUNTIME_CONFIG_KEYS
    rewind_modes: tuple[str, ...] = constants.REWIND_MODES

    strings = _read_json(PROVIDER / "strings.json")
    de_translations = _read_json(PROVIDER / "translations" / "de.json")

    for locale_name, payload in (
        ("strings.json", strings),
        ("translations/de.json", de_translations),
    ):
        config_entries = payload["config_entries"]
        for key in setup_keys | runtime_keys:
            assert key in config_entries, f"{locale_name} missing config_entries.{key}"
            label = config_entries[key]["label"]
            assert isinstance(label, str)
            assert label.strip(), f"{locale_name} empty label for {key}"

        rewind_options = config_entries["rewind_mode"]["options"]
        for mode in rewind_modes:
            assert mode in rewind_options, f"{locale_name} missing rewind_mode option {mode}"
            assert isinstance(rewind_options[mode], str)
            assert rewind_options[mode].strip()

        errors = payload["errors"]
        for error_key in ("invalid_album_uris", "reload_failed"):
            assert error_key in errors, f"{locale_name} missing errors.{error_key}"
            assert isinstance(errors[error_key], str)
            assert errors[error_key].strip()

        # The community catalog check of 2.11 requires these keys.
        assert payload["manifest"]["name"].strip(), f"{locale_name} manifest.name"
        assert payload["manifest"]["description"].strip(), f"{locale_name} manifest.description"
        assert payload["setup_flow"]["user"]["title"].strip(), f"{locale_name} setup_flow title"
        assert payload["setup_flow"]["user"]["description"].strip(), f"{locale_name} setup_flow"


def test_english_texts_live_only_in_strings_json() -> None:
    """No Python string literal of the provider repeats a text of strings.json."""
    texts = _values(_read_json(PROVIDER / "strings.json"))
    for path in PROVIDER.glob("*.py"):
        literals = {
            node.value
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        assert not literals & texts, f"{path.name} repeats {literals & texts}"


def test_readme_keeps_latest_unpinned() -> None:
    """README keeps Docker instructions on :latest without pinning a fixed 2.10.14 image tag."""
    content = (REPOSITORY / "README.md").read_text(encoding="utf-8")
    assert "ghcr.io/music-assistant/server:latest" in content
    assert "ghcr.io/music-assistant/server:2.10.14" not in content


def test_modules_import_as_server_provider_package(tmp_path: Path) -> None:
    """Every module imports when the server loads the folder as music_assistant.providers.<domain>."""
    result = _import_as_server_package(PROVIDER, tmp_path)
    assert result.returncode == 0, result.stderr


def test_import_fails_on_a_text_missing_in_strings_json(tmp_path: Path) -> None:
    """A config entry text missing in strings.json fails the import, not the served form."""
    folder = tmp_path / DOMAIN
    shutil.copytree(PROVIDER, folder, ignore=shutil.ignore_patterns("__pycache__"))
    strings = _read_json(folder / "strings.json")
    del strings["config_entries"]["rewind_mode"]["options"]["adaptive"]
    (folder / "strings.json").write_text(json.dumps(strings), encoding="utf-8")

    result = _import_as_server_package(folder, tmp_path)
    assert result.returncode != 0
    assert "KeyError" in result.stderr
    assert "config_entries.rewind_mode.options.adaptive" in result.stderr


def test_import_names_a_missing_top_level_section_of_strings_json(tmp_path: Path) -> None:
    """A missing top-level section is named by its own key, as it appears in the file."""
    folder = tmp_path / DOMAIN
    shutil.copytree(PROVIDER, folder, ignore=shutil.ignore_patterns("__pycache__"))
    strings = _read_json(folder / "strings.json")
    del strings["config_entries"]
    (folder / "strings.json").write_text(json.dumps(strings), encoding="utf-8")

    result = _import_as_server_package(folder, tmp_path)
    assert result.returncode != 0
    assert "KeyError: 'strings.json has no config_entries'" in result.stderr


def _import_as_server_package(provider: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Import every module of ``provider`` in an isolated interpreter the way the server does."""
    # The server imports f".{domain}" from music_assistant.providers, so an absolute import of the
    # repository package name only works in this checkout. An isolated interpreter started outside
    # the repository has no such package on sys.path, which is the situation inside the container.
    script = (
        "import importlib, importlib.util, sys\n"
        f"name = 'music_assistant.providers.{DOMAIN}'\n"
        f"folder = {str(provider)!r}\n"
        "spec = importlib.util.spec_from_file_location(\n"
        "    name, folder + '/__init__.py', submodule_search_locations=[folder]\n"
        ")\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[name] = module\n"
        "spec.loader.exec_module(module)\n"
        f"for sub in {sorted(p.stem for p in provider.glob('*.py') if p.stem != '__init__')!r}:\n"
        "    importlib.import_module(f'{name}.{sub}')\n"
        "assert callable(module.setup)\n"
        "assert module.SUPPORTED_FEATURES\n"
    )
    return subprocess.run(  # noqa: S603 - fixed interpreter and script built above
        [sys.executable, "-I", "-c", script],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_icon_only_draws() -> None:
    """The icon is a small SVG without scripts, event handlers or references out of the file."""
    path = PROVIDER / "icon.svg"
    assert path.is_file(), "the provider has no icon.svg"
    content = path.read_text(encoding="utf-8")
    assert len(content.encode()) <= MAX_ICON_BYTES, "the icon is larger than 5 KB"
    assert "<!" not in content.replace("<!--", ""), "the icon holds a declaration"
    root = ET.fromstring(content)  # noqa: S314 - declarations are refused above
    assert root.tag == f"{SVG}svg"
    for element in root.iter():
        assert element.tag.startswith(SVG), f"{element.tag} is not an SVG element"
        assert element.tag.removeprefix(SVG) not in {"script", "foreignObject", "a", "animate"}
        for key, value in element.attrib.items():
            assert not key.lower().startswith("on"), f"event handler {key}"
            targets = [*re.findall(r"url\(\s*['\"]?([^'\")]*)", value)]
            if key.endswith("href"):
                targets.append(value)
            assert all(target.startswith("#") for target in targets), f"{key} refers out"


def _manifest() -> dict[str, Any]:
    """Return the content of the manifest."""
    manifest = _read_json(PROVIDER / "manifest.json")
    assert isinstance(manifest, dict)
    return manifest


def _values(texts: Any) -> set[str]:
    """Return the texts of nested texts."""
    if not isinstance(texts, dict):
        return {texts}
    return {text for value in texts.values() for text in _values(value)}


def _keys(texts: Any, prefix: str = "") -> set[str]:
    """Return the keys of nested texts, joined with dots."""
    if not isinstance(texts, dict):
        return {prefix}
    return {key for name, value in texts.items() for key in _keys(value, f"{prefix}{name}.")}


def _read_json(path: Path) -> Any:
    """Return the content of a JSON file, refusing NaN, Infinity and a key that appears twice."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in items]
        assert len(keys) == len(set(keys)), f"{path.name} has a key twice"
        return dict(items)

    def constant(value: str) -> None:
        msg = f"{path.name} holds {value}"
        raise AssertionError(msg)

    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=constant
    )
