# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""
Document Migration
^^^^^^^^^^^^^^^^^^

Rewrites a document written against an older schema of its kind into the current one, then reads the result with the
kind's own reader, so a migration never writes a document this venngram would refuse. Every reader reads only its
kind's current schema and refuses an older document as too old (:class:`~venngram.errors.OlderSchemaError`), naming
this command; this module is the one place that still understands the older schemas, and it is how an older
pre-release document is brought current (see the documentation's "Versions and evolution").

.. code-block:: bash

    python -m venngram.migrate old_map.yaml            # the migrated document on stdout, the steps on stderr
    python -m venngram.migrate old_map.yaml --write    # in place
    python -m venngram.migrate units.safetensors --write   # a unit set sidecar, in place

The steps, by kind:

==================  ==========  ==================================================================================
kind                step        change
==================  ==========  ==================================================================================
component map       1 -> 2      ``facts`` is renamed ``properties``
component map       2-6 -> 7    none (each schema added to the one before: ``kinds``, ``stacks`` and per-row
                                ``layers``, then ``optional``, ``layout``, ``unit_block`` and ``execution``)
overlay map         4 -> 5      none (schema 5 adds templates)
support record      1 -> 2      the top-level steering contract moves under ``sections.steering``
support record      2-8 -> 9    ``sections.steering`` is renamed ``treatments``, ``circuits.evidence`` ``levels``
support record      9 -> 10     none (schema 10 adds ``passes`` to the ``treatments`` section)
address book        1-13 -> 14  none (each schema added a feature to the one before; 14 adds a stage's ``visit`` and
                                the ``low_rank_map`` operand)
op_specs            1-3 -> 4    none (schema 2 adds parameter targets, 3 path targets and ``choices``, 4 the
                                ``low_rank_map`` operand kind)
unit set sidecar    1 -> 2      its header's schema only (schema 2 adds element masks); its sets are unchanged
==================  ==========  ==================================================================================

A rule set, a ``weight_patch`` document, a ``graph_subset`` document and a ``unit_table`` document have one schema
each, so they are current already. A book that names graphs or tables reads them relative to ``base_dir`` (the
document's directory, from the command line). A sidecar's sha256 changes with its header, so a book citing an older
sidecar is migrated with it: with ``write``, the sidecars it cites are rewritten in place and the book cites their new
sha256 (without it, such a book is refused by name). A document newer than this venngram reads is refused as
:class:`~venngram.errors.NewerSchemaError`.

.. warning:: This is an experimental API and may change in a future release.
"""
import argparse
import copy
import hashlib
import json
import struct
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import yaml

#: The directory a document being migrated sits in, so a book's graphs resolve (:func:`migrate`'s ``base_dir``).
_BASE: ContextVar[Path | None] = ContextVar("venngram_migrate_base", default=None)
#: Whether a migration may rewrite the sidecars a book cites (:func:`migrate`'s ``write``).
_WRITE: ContextVar[bool] = ContextVar("venngram_migrate_write", default=False)

#: The oldest schema venngram ever wrote, by kind: a document older than that is malformed rather than old.
_OLDEST = {"component_map": 1, "overlay_map": 4, "support_record": 1, "address_book": 1, "op_specs": 1, "units": 1}
#: The support record section names of schemas 1 to 8, by their schema 9 names.
_SECTION_RENAMES = {"steering": "treatments"}


def kind_of(doc: Mapping[str, Any]) -> str:
    """The kind of a document: its ``kind`` key, or for the kinds that carry none, its shape (``overlay`` for an
    overlay map, ``architecture`` and ``components`` for a component map, ``sets`` for an address book)."""
    if isinstance(doc.get("kind"), str):
        return doc["kind"]
    if "overlay" in doc:
        return "overlay_map"
    if "architecture" in doc and "components" in doc:
        return "component_map"
    if "sets" in doc:
        return "address_book"
    raise ValueError("the document is not a kind venngram migrates: it has no `kind`, and is not a component map, an "
                     "overlay map or an address book by its keys.")


def _older(doc: Mapping[str, Any], kind: str, current: int, source: str) -> int | None:
    """``doc``'s schema when it is older than ``current`` and one venngram wrote, else ``None`` (current, newer or
    malformed, which the kind's reader then refuses by name)."""
    version = doc.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version >= current:
        return None
    if version < _OLDEST[kind]:
        raise ValueError(f"{source}: {kind} schema {version} is older than any schema venngram wrote "
                         f"({_OLDEST[kind]} to {current}), so there is nothing to migrate it from.")
    return version


def _restamp(doc: dict[str, Any], kind: str, label: str, current: int, source: str, steps: list[str]) -> None:
    version = _older(doc, kind, current, source)
    if version is not None:
        steps.append(f"{label} {version} -> {current}: version only")
        doc["schema_version"] = current


def _component_map(doc: dict[str, Any], source: str, steps: list[str]) -> dict[str, Any]:
    from venngram.maps.schema import COMPONENT_MAP_SCHEMA_VERSION, from_document

    version = _older(doc, "component_map", COMPONENT_MAP_SCHEMA_VERSION, source)
    if version is not None:
        if version < 2:
            if "facts" in doc:
                doc["properties"] = doc.pop("facts")
            steps.append("component map 1 -> 2: `facts` renamed `properties`")
        if max(version, 2) < COMPONENT_MAP_SCHEMA_VERSION:
            steps.append(f"component map {max(version, 2)} -> {COMPONENT_MAP_SCHEMA_VERSION}: version only")
        doc["schema_version"] = COMPONENT_MAP_SCHEMA_VERSION
    from_document(doc, source)
    return doc


def _overlay_map(doc: dict[str, Any], source: str, steps: list[str]) -> dict[str, Any]:
    from venngram.maps.overlay import OVERLAY_SCHEMA_VERSION, overlay_from_document

    _restamp(doc, "overlay_map", "overlay map", OVERLAY_SCHEMA_VERSION, source, steps)
    overlay_from_document(doc, source)
    return doc


def _support_record(doc: dict[str, Any], source: str, steps: list[str]) -> dict[str, Any]:
    from venngram.support import SCHEMA_VERSION, SupportRecord

    version = _older(doc, "support_record", SCHEMA_VERSION, source)
    if version == 1:
        head = {k: doc[k] for k in ("name", "description") if k in doc}
        steering = {k: v for k, v in doc.items() if k not in ("schema_version", "kind", "name", "description")}
        doc = {"schema_version": 2, "kind": "support_record", **head, "sections": {"steering": steering}}
        steps.append("support record 1 -> 2: the steering contract moved under `sections.steering`")
        version = 2
    if version is not None and version < 9:
        sections = doc.get("sections")
        if not isinstance(sections, Mapping):
            raise ValueError(f"{source}: `sections` maps each contract the consumer offers to its declaration.")
        renamed: dict[Any, Any] = {}
        for name, body in sections.items():
            new = _SECTION_RENAMES.get(name, name) if isinstance(name, str) else name
            if new in renamed:
                raise ValueError(f"{source}: the record declares its `{new}` section twice (once by its schema 1 to "
                                 "8 name).")
            if new == "circuits" and isinstance(body, Mapping) and "evidence" in body:
                body = {("levels" if k == "evidence" else k): v for k, v in body.items()}
            renamed[new] = body
        doc = {**doc, "schema_version": 9, "sections": renamed}
        steps.append(f"support record {version} -> 9: `sections.steering` is now `treatments` and "
                     "`circuits.evidence` `levels`")
    _restamp(doc, "support_record", "support record", SCHEMA_VERSION, source, steps)
    SupportRecord.from_mapping(doc, source=source)
    return doc


def _sidecar_refs(value: Any) -> Iterator[dict[str, Any]]:
    """Every sidecar reference (``{file, key, sha256}``) in a book's sets, wherever it is nested."""
    if isinstance(value, Mapping):
        if isinstance(value.get("file"), str) and "key" in value:
            yield value  # type: ignore[misc]
            return
        for v in value.values():
            yield from _sidecar_refs(v)
    elif isinstance(value, list):
        for v in value:
            yield from _sidecar_refs(v)


def _read_header(path: Path) -> tuple[dict[str, Any], bytes]:
    """A safetensors file's header and its data, as written."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: not a safetensors file (no header length).")
    (n,) = struct.unpack("<Q", raw[:8])
    try:
        header = json.loads(raw[8:8 + n])
    except ValueError as err:
        raise ValueError(f"{path}: unreadable safetensors header: {err}.") from None
    return header, raw[8 + n:]


def sidecar_version(path: str | Path) -> int | None:
    """The schema of the unit set sidecar at ``path``, or ``None`` when it is not one (another kind of sidecar, or not
    a venngram file)."""
    try:
        header, _ = _read_header(Path(path))
    except (ValueError, OSError):
        return None
    meta = header.get("__metadata__") or {}
    if "venngram.sets" not in meta or meta.get("venngram.kind") not in (None, "units"):
        return None
    try:
        return int(meta.get("venngram.schema_version", ""))
    except ValueError:
        return None


def migrate_sidecar(path: str | Path, *, write: bool = True) -> tuple[str, str, list[str]]:
    """Rewrite the unit set sidecar at ``path`` to the current sidecar schema: only its header's schema changes, so
    its sets read the same. Returns its sha256 before and after, and the steps taken (empty when it is current
    already); with ``write`` false, the file is left as it is and the sha256 after is the one it would have.

    Raises:
        ValueError: If ``path`` is not a unit set sidecar, or is of a schema venngram never wrote.
        venngram.errors.NewerSchemaError: If it is newer than this venngram reads.
    """
    from venngram.errors import NewerAddressSchemaError
    from venngram.units import read_units, SIDECAR_SCHEMA_VERSION

    path = Path(path)
    version = sidecar_version(path)
    if version is None:
        raise ValueError(f"{path}: not a venngram unit set sidecar (no `venngram.schema_version` and `venngram.sets` "
                         "metadata).")
    if version > SIDECAR_SCHEMA_VERSION:
        raise NewerAddressSchemaError(f"{path}: sidecar schema {version} is newer than this venngram reads "
                                      f"({SIDECAR_SCHEMA_VERSION}); upgrade venngram.", kind="units", version=version,
                                      newest=SIDECAR_SCHEMA_VERSION)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    if version == SIDECAR_SCHEMA_VERSION:
        return before, before, []
    if version < _OLDEST["units"]:
        raise ValueError(f"{path}: sidecar schema {version} is older than any schema venngram wrote.")
    header, data = _read_header(path)
    header["__metadata__"] = {**header["__metadata__"], "venngram.schema_version": str(SIDECAR_SCHEMA_VERSION)}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # safetensors aligns the data to eight bytes
    content = struct.pack("<Q", len(raw)) + raw + data
    after = hashlib.sha256(content).hexdigest()
    steps = [f"unit set sidecar {version} -> {SIDECAR_SCHEMA_VERSION}: header only (sha256 {before} -> {after})"]
    if write:
        path.write_bytes(content)
        sets = json.loads(header["__metadata__"]["venngram.sets"])
        for key, info in sets.items():  # the rewritten file reads with the current reader
            if info.get("form") != "elements":
                read_units(path, key, sha256=after)
    return before, after, steps


def _book_sidecars(doc: dict[str, Any], source: str, steps: list[str]) -> None:
    """Migrate the older unit set sidecars ``doc``'s sets cite, and cite their new sha256 (see the module docs)."""
    base = _BASE.get() or Path(".")
    refs = [r for r in _sidecar_refs(doc.get("sets") or {}) if str(r["file"]).endswith(".safetensors")]
    files = {r["file"]: base / r["file"] for r in refs}
    older = [f for f, path in files.items() if path.is_file() and (sidecar_version(path) or 2) < 2]
    if not older:
        return
    if not _WRITE.get():
        raise ValueError(f"{source}: the book cites unit set sidecars of an older schema ({sorted(older)}), whose "
                         "sha256 changes when they are migrated; migrate the book with them, in place: "
                         f"`python -m venngram.migrate {source} --write`.")
    for file in older:
        _, after, done = migrate_sidecar(files[file])
        steps += [f"{file}: {step}" for step in done]
        for ref in refs:
            if ref["file"] == file and "sha256" in ref:
                ref["sha256"] = after


def _book(doc: dict[str, Any], source: str, steps: list[str]) -> dict[str, Any]:
    from venngram.book import AddressBook, SCHEMA_VERSION

    _restamp(doc, "address_book", "address book", SCHEMA_VERSION, source, steps)
    _book_sidecars(doc, source, steps)
    AddressBook.from_mapping(doc, source=source, base_dir=_BASE.get())
    return doc


def _op_specs(doc: dict[str, Any], source: str, steps: list[str]) -> dict[str, Any]:
    from venngram.ops import OP_SPECS_SCHEMA_VERSION, read_op_specs

    _restamp(doc, "op_specs", "op_specs", OP_SPECS_SCHEMA_VERSION, source, steps)
    read_op_specs(doc, source=source, register=False)
    return doc


def _current(read: Callable[[dict[str, Any], str], Any]) -> Callable[[dict[str, Any], str, list[str]], Any]:
    def step(doc: dict[str, Any], source: str, steps: list[str]) -> dict[str, Any]:
        read(doc, source)
        return doc

    return step


def _graph(doc: dict[str, Any], source: str) -> Any:
    from venngram.graphs import GraphSubset

    return GraphSubset.from_mapping(doc, source=source, base_dir=_BASE.get())


def _table(doc: dict[str, Any], source: str) -> Any:
    from venngram.tables import UnitTable

    return UnitTable.from_mapping(doc, source=source, base_dir=_BASE.get())


def _weight_patch(doc: dict[str, Any], source: str) -> Any:
    from venngram.patches import weight_patch_from_mapping

    return weight_patch_from_mapping(doc, source=source, check_file=False)  # migrating a document reads no sidecar


def _rules(doc: dict[str, Any], source: str) -> Any:
    from venngram.maps.rules import rules_from_document

    return rules_from_document(doc, source)


_STEPS: dict[str, Callable[[dict[str, Any], str, list[str]], dict[str, Any]]] = {
    "component_map": _component_map, "overlay_map": _overlay_map,
    "support_record": _support_record, "address_book": _book, "rules": _current(_rules),
    "op_specs": _op_specs, "weight_patch": _current(_weight_patch), "graph_subset": _current(_graph),
    "unit_table": _current(_table)}


def migrate(doc: Mapping[str, Any], *, source: str = "<document>", base_dir: str | Path | None = None,
            write: bool = False) -> tuple[dict[str, Any], list[str]]:
    """``doc`` rewritten to its kind's current schema, and the steps taken (empty when it is current already).
    ``base_dir`` is the document's directory, which a book's graphs and a graph's sidecars resolve against. With
    ``write``, the older unit set sidecars a book cites are rewritten in place (see the module docs); nothing else is
    written.

    Raises:
        NewerSchemaError: If the document is newer than this venngram reads.
        ValueError: If its kind has no migration here, it is malformed (a reader's own refusal, by name), or it is a
            book citing older sidecars and ``write`` is false.
    """
    if not isinstance(doc, Mapping):
        raise ValueError(f"{source}: a document is a mapping, got {type(doc).__name__}.")
    kind = kind_of(doc)
    if kind not in _STEPS:
        raise ValueError(f"{source}: venngram migrates {sorted(_STEPS)}, not `{kind}`.")
    steps: list[str] = []
    base, writing = _BASE.set(Path(base_dir) if base_dir is not None else None), _WRITE.set(write)
    try:
        return _STEPS[kind](copy.deepcopy(dict(doc)), source, steps), steps
    finally:
        _BASE.reset(base)
        _WRITE.reset(writing)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m venngram.migrate",
                                     description="Rewrite a venngram document to its kind's current schema.")
    parser.add_argument("path", help="a YAML document, or a unit set sidecar (.safetensors)")
    parser.add_argument("--write", action="store_true", help="rewrite the file in place instead of printing it (a "
                        "book's older sidecars are rewritten with it)")
    args = parser.parse_args(argv)
    path = Path(args.path)
    try:
        if path.suffix == ".safetensors":
            _, after, steps = migrate_sidecar(path, write=args.write)
            for step in steps or ["current already"]:
                print(f"{path}: {step}", file=sys.stderr)
            if steps and not args.write:
                print(f"{path}: not rewritten (pass --write); a book citing it cites sha256 {after} after, or migrate "
                      "the book with --write to rewrite both", file=sys.stderr)
            return 0
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        migrated, steps = migrate(doc, source=str(path), base_dir=path.parent, write=args.write)
    except (ValueError, OSError) as err:
        print(f"{path}: {err}", file=sys.stderr)
        return 1
    for step in steps or ["current already"]:
        print(f"{path}: {step}", file=sys.stderr)
    text = yaml.safe_dump(migrated, sort_keys=False)
    if args.write:
        path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["kind_of", "main", "migrate", "migrate_sidecar", "sidecar_version"]
