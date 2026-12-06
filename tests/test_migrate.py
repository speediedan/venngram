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
"""Golden fixtures of every published schema: the current one of each kind is read by today's strict reader, and every
older one is refused by it as too old, by name, and migrated to the current schema, which then reads."""
import hashlib
import json
import struct
from pathlib import Path

import pytest
import yaml

from venngram import AddressBook, NewerSchemaError, OlderSchemaError
from venngram.graphs import GraphSubset
from venngram.maps import from_document
from venngram.maps.overlay import overlay_from_document
from venngram.maps.rules import rules_from_document
from venngram.migrate import kind_of, main, migrate, sidecar_version
from venngram.ops import read_op_specs
from venngram.patches import weight_patch_from_mapping
from venngram.support import SupportRecord
from venngram.tables import UnitTable
from venngram.units import read_units, write_units

SCHEMAS = Path(__file__).parent / "schemas"
FIXTURES = sorted(SCHEMAS.glob("*.yaml"))
CURRENT = {"component_map": 7, "overlay_map": 5, "support_record": 10, "address_book": 14, "rules": 2,
           "op_specs": 4, "weight_patch": 1, "graph_subset": 1, "unit_table": 1}
READERS = {
    "component_map": lambda doc, source: from_document(doc, source),
    "overlay_map": lambda doc, source: overlay_from_document(doc, source),
    "support_record": lambda doc, source: SupportRecord.from_mapping(doc, source=source),
    "address_book": lambda doc, source: AddressBook.from_mapping(doc, source=source, base_dir=SCHEMAS),
    "rules": lambda doc, source: rules_from_document(doc, source),
    "op_specs": lambda doc, source: read_op_specs(doc, source=source, register=False),
    "weight_patch": lambda doc, source: weight_patch_from_mapping(doc, source=source, check_file=False),
    "graph_subset": lambda doc, source: GraphSubset.from_mapping(doc, source=source, base_dir=SCHEMAS),
    "unit_table": lambda doc, source: UnitTable.from_mapping(doc, source=source, base_dir=SCHEMAS)}
CURRENT_FIXTURES = [p for p in FIXTURES if int(p.stem.rsplit("_v", 1)[1]) == CURRENT[p.stem.rsplit("_v", 1)[0]]]
OLDER_FIXTURES = [p for p in FIXTURES if p not in CURRENT_FIXTURES]


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_every_published_schema_has_a_fixture():
    names = {p.stem for p in FIXTURES}
    assert {f"component_map_v{v}" for v in range(1, 8)} | {"overlay_map_v4", "overlay_map_v5",
                                                            "support_record_v1",
                                                            "support_record_v2", "support_record_v3",
                                                            "support_record_v4", "support_record_v5",
                                                            "support_record_v6", "support_record_v7",
                                                            "support_record_v8", "support_record_v9",
                                                            "support_record_v10",
                                                            "graph_subset_v1", "unit_table_v1",
                                                            "address_book_v1",
                                                            "address_book_v2", "address_book_v3",
                                                            "address_book_v4", "address_book_v5",
                                                            "address_book_v6", "address_book_v7",
                                                            "address_book_v8", "address_book_v9",
                                                            "address_book_v10", "address_book_v11", "address_book_v12",
                                                            "address_book_v13", "address_book_v14",
                                                            "rules_v2",
                                                            "op_specs_v1", "op_specs_v2", "op_specs_v3", "op_specs_v4",
                                                            "weight_patch_v1"} == names
    assert {p.stem.rsplit("_v", 1)[0] for p in CURRENT_FIXTURES} == set(CURRENT)  # a reader golden for every kind


@pytest.mark.parametrize("path", CURRENT_FIXTURES, ids=lambda p: p.stem)
def test_a_current_fixture_reads_and_is_left_as_it_is(path):
    doc = load(path)
    kind = kind_of(doc)
    assert kind == path.stem.rsplit("_v", 1)[0] and doc["schema_version"] == CURRENT[kind]
    READERS[kind](doc, path.name)
    assert migrate(doc, source=path.name, base_dir=path.parent) == (doc, [])


@pytest.mark.parametrize("path", OLDER_FIXTURES, ids=lambda p: p.stem)
def test_an_older_fixture_is_refused_by_its_reader_and_migrates_to_a_current_document_once(path):
    doc = load(path)
    kind = kind_of(doc)
    assert kind == path.stem.rsplit("_v", 1)[0]
    with pytest.raises(OlderSchemaError, match=rf"{path.name}: this .* is schema {doc['schema_version']}, older than "
                                               rf"the one .* schema this venngram reads \({CURRENT[kind]}\); bring "
                                               rf"it current with `python -m venngram.migrate {path.name} --write`"
                       ) as caught:
        READERS[kind](doc, path.name)
    assert (caught.value.version, caught.value.current) == (doc["schema_version"], CURRENT[kind])
    migrated, steps = migrate(doc, source=path.name, base_dir=path.parent)
    assert steps and migrated["schema_version"] == CURRENT[kind]
    READERS[kind](migrated, path.name)
    again, more = migrate(migrated, source=path.name, base_dir=path.parent)
    assert again == migrated and more == []  # a current document is left as it is
    assert load(path) == doc  # never in place


def test_the_steps_are_the_documented_changes():
    migrated, steps = migrate(load(SCHEMAS / "component_map_v1.yaml"))
    assert migrated["properties"] == {"golden_note": "schema 1"} and "facts" not in migrated
    assert steps == ["component map 1 -> 2: `facts` renamed `properties`", "component map 2 -> 7: version only"]
    record, steps = migrate(load(SCHEMAS / "support_record_v1.yaml"))
    assert record["sections"] == {"treatments": {"ops": ["add", "scale"], "targets": ["units"], "tokens": ["all"]}}
    assert record["name"] == "golden-steerer" and record["schema_version"] == 10
    assert steps == ["support record 1 -> 2: the steering contract moved under `sections.steering`",
                     "support record 2 -> 9: `sections.steering` is now `treatments` and `circuits.evidence` `levels`",
                     "support record 9 -> 10: version only"]
    traced = {"schema_version": 6, "kind": "support_record", "sections": {"circuits": {"evidence": ["traced"]}}}
    record, steps = migrate(traced)
    assert record["sections"] == {"circuits": {"levels": ["traced"]}} and record["schema_version"] == 10
    record, steps = migrate(load(SCHEMAS / "support_record_v6.yaml"))
    assert record["schema_version"] == 10 and len(steps) == 2  # uses neither old name: restamped only
    book, steps = migrate(load(SCHEMAS / "address_book_v1.yaml"))
    assert book["schema_version"] == 14 and steps == ["address book 1 -> 14: version only"]
    specs, steps = migrate(load(SCHEMAS / "op_specs_v1.yaml"))
    assert specs["schema_version"] == 4 and steps == ["op_specs 1 -> 4: version only"]
    overlay, steps = migrate(load(SCHEMAS / "overlay_map_v4.yaml"))
    assert overlay["schema_version"] == 5 and steps == ["overlay map 4 -> 5: version only"]


@pytest.mark.parametrize("doc, error, match", [
    ({"schema_version": 99, "architecture": "X", "components": {}}, NewerSchemaError, "newer than this venngram"),
    ({"schema_version": 1, "kind": "index"}, ValueError, "not `index`"),
    ({"name": "nothing"}, ValueError, "not a kind venngram migrates"),
    ({"schema_version": 2, "architecture": "X", "facts": {}, "components": {}}, ValueError,
     "`facts` is named `properties`"),
    ({"schema_version": 0, "architecture": "X", "components": {}}, ValueError, "older than any schema venngram wrote"),
    ({"schema_version": 3, "overlay": "x", "roles": {"a": "adapter"}}, ValueError,
     "older than any schema venngram wrote"),
])
def test_what_cannot_be_migrated_is_refused_by_name(doc, error, match):
    with pytest.raises(error, match=match):
        migrate(doc)


def test_the_command_prints_or_writes_the_migrated_document(tmp_path, capsys):
    path = tmp_path / "map.yaml"
    path.write_text((SCHEMAS / "component_map_v1.yaml").read_text())
    assert main([str(path)]) == 0
    out = capsys.readouterr()
    assert yaml.safe_load(out.out)["schema_version"] == 7 and "`facts` renamed" in out.err
    assert load(path)["schema_version"] == 1  # printed, not written
    assert main([str(path), "--write"]) == 0 and load(path)["schema_version"] == 7
    path.write_text("schema_version: 1\nkind: index\n")
    assert main([str(path)]) == 1 and "not `index`" in capsys.readouterr().err


def _schema_1_sidecar(path, units, axis):
    """A unit set sidecar as schema 1 wrote it: the current file with its header's schema set back to 1."""
    write_units(path, {"units": (units, axis)})
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    header["__metadata__"]["venngram.schema_version"] = "1"
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(struct.pack("<Q", len(head)) + head + raw[8 + n:])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_book_citing_an_older_sidecar_is_migrated_with_it(tmp_path, capsys):
    digest = _schema_1_sidecar(tmp_path / "units.safetensors", list(range(0, 900, 3)), 1024)
    ref = {"file": "units.safetensors", "key": "units", "sha256": digest}
    book = {"schema_version": 12, "name": "b", "portability": "checkpoint",
            "applies_to": {"models": [{"id": "org/m", "revision": "abc"}]},
            "sets": {"wide": {"point": "mlp.out.hook_in", "layers": [3, 4], "units": {3: ref, 4: [1, 2]}}}}
    path = tmp_path / "book.yaml"
    path.write_text(yaml.safe_dump(book))
    with pytest.raises(ValueError, match=r"cites unit set sidecars of an older schema \(\['units.safetensors'\]\).*"
                                         r"`python -m venngram.migrate .*book.yaml --write`"):
        migrate(book, source=str(path), base_dir=tmp_path)
    assert main([str(path)]) == 1 and "cites unit set sidecars" in capsys.readouterr().err
    assert sidecar_version(tmp_path / "units.safetensors") == 1  # nothing written without --write
    assert main([str(path), "--write"]) == 0
    err = capsys.readouterr().err
    assert "address book 12 -> 14" in err and "units.safetensors: unit set sidecar 1 -> 2" in err
    migrated = load(path)
    new = migrated["sets"]["wide"]["units"][3]["sha256"]
    assert new != digest and sidecar_version(tmp_path / "units.safetensors") == 2
    assert read_units(tmp_path / "units.safetensors", "units", sha256=new) == (tuple(range(0, 900, 3)), 1024)
    assert AddressBook.from_file(path).schema_version == 14


def test_the_command_migrates_a_sidecar_alone(tmp_path, capsys):
    path = tmp_path / "u.safetensors"
    digest = _schema_1_sidecar(path, [1, 5], 8)
    assert main([str(path)]) == 0 and "not rewritten (pass --write)" in capsys.readouterr().err
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert main([str(path), "--write"]) == 0 and "unit set sidecar 1 -> 2" in capsys.readouterr().err
    assert sidecar_version(path) == 2 and read_units(path, "units") == ((1, 5), 8)
    assert main([str(path), "--write"]) == 0 and "current already" in capsys.readouterr().err
    (tmp_path / "x.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    assert main([str(tmp_path / "x.safetensors")]) == 1 and "not a venngram unit set sidecar" in \
        capsys.readouterr().err
