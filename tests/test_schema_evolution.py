"""Schema evolution: each reader reads its kind's current schema only, refusing a too-new and a too-old document
distinctly from a malformed one, and a registry lookup passes over documents of other schemas while a malformed
document of the schema it reads still fails."""
import warnings

import pytest
import yaml

pytest.importorskip("pyarrow")

from test_registry import build, directory, TINY  # noqa: E402

from venngram import NewerSchemaError, OlderSchemaError, registry  # noqa: E402
from venngram.book import AddressBook  # noqa: E402
from venngram.errors import AddressError, OlderAddressSchemaError  # noqa: E402
from venngram.maps import component_map_for, from_document  # noqa: E402
from venngram.maps.drafter import DraftingRules  # noqa: E402
from venngram.maps.overlay import overlay_from_document, OVERLAY_SCHEMA_VERSION  # noqa: E402
from venngram.maps.rules import rules_from_document  # noqa: E402
from venngram.maps.verification import read_record, RECORD_SCHEMA_VERSION  # noqa: E402
from venngram.ops import read_op_specs  # noqa: E402
from venngram.support import SupportRecord  # noqa: E402
from venngram.tables import UnitTable  # noqa: E402

LORA = {"schema_version": 5, "overlay": "peft.lora", "applies_when": {"module_names": ["lora_A"]},
        "roles": {"lora_A": "adapter:{key}"}}


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("VENNGRAM_CACHE", str(tmp_path / "cache"))
    registry.clear_cache()


@pytest.mark.parametrize("read, doc, kind", [
    (from_document, {**TINY, "schema_version": 99}, "component_map"),
    (overlay_from_document, {**LORA, "schema_version": OVERLAY_SCHEMA_VERSION + 1}, "component_map"),
    (rules_from_document, {"schema_version": 99, "kind": "rules", "name": "x", "verify": {}}, "rules"),
    (DraftingRules.from_mapping, {"schema_version": 99, "kind": "rules", "name": "x", "draft": {}}, "rules"),
    (SupportRecord.from_mapping, {"schema_version": 99, "kind": "support_record", "sections": {}}, "support_record"),
    (read_record, {"schema_version": 99, "architecture": "TinyDecoder"}, "verification_record"),
])
def test_a_too_new_document_is_refused_as_newer_not_as_malformed(read, doc, kind):
    with pytest.raises(NewerSchemaError, match="newer than this venngram reads") as err:
        read(doc)
    assert err.value.kind == kind and err.value.version > err.value.newest
    assert isinstance(err.value, ValueError)  # existing `except ValueError` handlers still see it


@pytest.mark.parametrize("read, doc, kind, current", [
    (from_document, {**TINY, "schema_version": 6}, "component_map", 7),
    (overlay_from_document, {**LORA, "schema_version": 4}, "component_map", OVERLAY_SCHEMA_VERSION),
    (SupportRecord.from_mapping, {"schema_version": 8, "kind": "support_record", "sections": {}}, "support_record", 10),
    (AddressBook.from_mapping, {"schema_version": 12, "sets": {"a": "role:adapter"}}, "address_book", 14),
    (read_op_specs, {"schema_version": 2, "kind": "op_specs", "ops": []}, "op_specs", 4),
])
def test_a_too_old_document_is_refused_as_older_by_name_with_the_migrate_command(read, doc, kind, current):
    with pytest.raises(OlderSchemaError, match=rf"is schema {doc['schema_version']}, older than the one .* schema this "
                                               rf"venngram reads \({current}\); bring it current with "
                                               r"`python -m venngram.migrate <file> --write`") as err:
        read(doc)
    assert (err.value.kind, err.value.version, err.value.current) == (kind, doc["schema_version"], current)
    assert isinstance(err.value, ValueError) and not isinstance(err.value, NewerSchemaError)
    assert isinstance(err.value, AddressError) == (kind == "address_book")
    assert isinstance(err.value, OlderAddressSchemaError) == (kind == "address_book")


@pytest.mark.parametrize("read, doc", [
    (AddressBook.from_mapping, {"schema_version": 99, "sets": {}}),
    (UnitTable.from_mapping, {"schema_version": 99, "kind": "unit_table"}),
])
def test_a_too_new_book_or_unit_table_is_both_newer_and_an_address_error(read, doc):
    with pytest.raises(NewerSchemaError) as err:
        read(doc)
    assert isinstance(err.value, AddressError)


def test_a_newer_map_is_passed_over_once_and_the_best_readable_one_served(tmp_path):
    newer = {**TINY, "schema_version": 99, "components": {"blocks.{i}": {"module": "h.{i}", "kind": "block"}}}
    first = directory(tmp_path / "newer", {"tiny.yaml": newer})  # ranked first: crawled first
    second = directory(tmp_path / "readable", {"tiny.yaml": TINY})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the index build cannot mine the newer map, and says so
        registry.set_registries([build(tmp_path, [first, second])])
    rows = registry.rows("component_map", "TinyDecoder")
    assert [r.schema_version for r in rows] == [99, 7]  # recorded on the row, so it is skipped unfetched
    with pytest.warns(registry.NewerSchemaWarning, match="schema 99 is newer than this venngram reads"):
        assert component_map_for("TinyDecoder").components["blocks.{i}"].module == "layers.{i}"
    with warnings.catch_warnings():
        warnings.simplefilter("error", registry.NewerSchemaWarning)  # once per document, not per lookup
        registry.lookup_map("TinyDecoder")


def test_a_row_without_a_recorded_schema_is_checked_when_loaded(tmp_path):
    import pyarrow.parquet as pq

    newer, older = {**TINY, "schema_version": 99}, {**TINY, "schema_version": 6}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        location = build(tmp_path, [directory(tmp_path / "n", {"tiny.yaml": newer}),
                                    directory(tmp_path / "o", {"tiny.yaml": older}),
                                    directory(tmp_path / "r", {"tiny.yaml": TINY})])
    for part in (tmp_path / "idx").glob("generations/*/kind=component_map/subject=*/rows.parquet"):
        pq.write_table(pq.read_table(part).drop(["schema_version"]), part)  # an index built before the column
    registry.set_registries([location])
    assert [r.schema_version for r in registry.rows("component_map", "TinyDecoder")] == [None, None, None]
    with pytest.warns(registry.NewerSchemaWarning) as caught:
        assert component_map_for("TinyDecoder").schema_version == 7
    assert len(caught) == 1  # the newer document warns; the older one is passed over quietly
    assert registry.passed_over_older("TinyDecoder") == [6]


def test_a_malformed_map_of_a_readable_schema_still_fails_by_name(tmp_path):
    broken = {**TINY, "components": {"blocks.{i}": {"module": "layers.{i}", "kind": "no-such-kind"}}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        registry.set_registries([build(tmp_path, [directory(tmp_path / "b", {"tiny.yaml": broken}),
                                                  directory(tmp_path / "r", {"tiny.yaml": TINY})])])
    with pytest.raises(ValueError, match="no-such-kind") as err:
        registry.lookup_map("TinyDecoder")
    assert not isinstance(err.value, NewerSchemaError)


def test_a_newer_overlay_is_passed_over_for_the_readable_one(tmp_path):
    newer = {**LORA, "schema_version": OVERLAY_SCHEMA_VERSION + 1, "roles": {"lora_A": "adapter:{key}:v6"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        registry.set_registries([build(tmp_path, [directory(tmp_path / "n", {"lora.yaml": newer}),
                                                  directory(tmp_path / "r", {"lora.yaml": LORA})])])
    with pytest.warns(registry.NewerSchemaWarning, match="overlay"):
        overlay = registry.lookup_overlay("peft.lora")
    assert overlay is not None and overlay.to_mapping()["roles"] == LORA["roles"]


def test_mined_rules_newer_than_this_venngram_are_passed_over(tmp_path):
    location = build(tmp_path, [directory(tmp_path / "r", {"tiny.yaml": TINY})])
    (mined,) = (tmp_path / "idx").glob("generations/*/mined_rules.yaml")
    doc = yaml.safe_load(mined.read_text())
    mined.write_text(yaml.safe_dump({**doc, "schema_version": 99}))
    with pytest.warns(registry.NewerSchemaWarning, match="rules schema 99"):
        assert registry.mined_rules(locations=[location]) == []


def test_newest_readable_follows_each_kind_and_overlay_subjects():
    from venngram.maps.schema import COMPONENT_MAP_SCHEMA_VERSION

    assert registry.newest_readable("component_map", "LlamaForCausalLM") == COMPONENT_MAP_SCHEMA_VERSION
    assert registry.newest_readable("component_map", "overlay:peft.lora") == OVERLAY_SCHEMA_VERSION
    assert registry.newest_readable("verification_record") == RECORD_SCHEMA_VERSION


RECORD = {"schema_version": RECORD_SCHEMA_VERSION, "architecture": "TinyDecoder", "status": "verified",
          "checks": {}, "later_annotation": "ignored"}


@pytest.mark.parametrize("doc, match", [
    ({"architecture": "TinyDecoder", "status": "verified"}, "has no `schema_version`"),
    ({**RECORD, "schema_version": "1"}, "is an integer"),
    ({**RECORD, "schema_version": 0}, "older than any this venngram reads"),
    ({**RECORD, "architecture": ""}, "names no `architecture`"),
    (["not", "a", "record"], "is a mapping"),
])
def test_an_unreadable_verification_record_is_refused_by_name(doc, match):
    with pytest.raises(ValueError, match=match) as err:
        read_record(doc)
    assert not isinstance(err.value, NewerSchemaError)
    assert read_record(RECORD) == RECORD  # a key it does not know is kept, not refused


def test_verify_against_a_newer_record_refuses_before_running():
    from venngram.maps.verification import verify

    with pytest.raises(NewerSchemaError, match="verification record schema 99"):
        verify(object(), against={**RECORD, "schema_version": 99})


def test_a_newer_verification_record_vouches_for_no_map(tmp_path):
    newer = directory(tmp_path / "newer", {"tiny.yaml": TINY},
                      {"tiny.record.yaml": {**RECORD, "schema_version": 99}})
    with pytest.warns(registry.NewerSchemaWarning, match="verification_record schema 99"):
        location = build(tmp_path, [newer])
    registry.set_registries([location])
    assert registry.rows("component_map", "TinyDecoder")[0].status == "unverified"
    readable = directory(tmp_path / "readable", {"tiny.yaml": TINY}, {"tiny.record.yaml": RECORD})
    registry.set_registries([build(tmp_path, [readable], name="idx2")])
    assert registry.rows("component_map", "TinyDecoder")[0].status == "verified"
