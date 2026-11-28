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
"""Support records by section: opt-in contracts, unknown sections skipped by name, declared extensions."""
import warnings

import pytest
import yaml

import venngram.deprecation
from venngram.deprecation import VenngramDeprecationWarning

from venngram.book import AddressBook
from venngram.conformance import check
from venngram.ops import Support
from venngram.store import load, publish
from venngram.support import (as_record, CircuitSupport, register_support_section, support_sections, SupportRecord,
                              TuningSupport, UnknownSupportSectionWarning)

TUNER = {"schema_version": 2, "kind": "support_record", "name": "tuner", "sections": {
    "tuning": {"fields": ["role", "name", "module", "layers", "stack", "component", "leaf"], "targets": ["param"],
               "units": "none", "naming_schemes": ["physical"]}}}


def book(sets, **top):
    return AddressBook.from_mapping({"schema_version": 1, "name": "b", "sets": sets, **top}, source="b")


def test_default_tuning_support_does_not_advertise_execution_passes():
    doc = {"schema_version": 2, "kind": "support_record", "sections": {"tuning": {}}}
    record = SupportRecord.from_mapping(doc)
    written = record.to_mapping()
    assert written["schema_version"] == 2
    assert "passes" not in written["sections"]["tuning"]["fields"]
    assert SupportRecord.from_mapping(written) == record


def test_a_tuning_section_refuses_what_its_consumer_cannot_tune():
    record = SupportRecord.from_mapping(TUNER)
    assert record.tuning is not None and record.treatments is None and record.circuits is None
    assert record.check_book(book({"top": "role:adapter & layers:-4:", "attn": {"component": "attn.*"}})) == []
    refusals = record.check_book(book({"site": {"point": "resid_post", "layers": 3},
                                       "neurons": {"module": "mlp.down_proj", "units": [1, 2]}},
                                      requires={"naming_scheme": "tl"}))
    assert refusals == [
        "b: it is written in `tl` names; this consumer's views provide ['physical']",
        "b: set `site`: the fields ['point'] are not honoured (honoured: ['role', 'name', 'module', 'layers', "
        "'stack', 'component', 'leaf'])",
        "b: set `site`: it selects a `site`, which this consumer does not tune (it tunes ['param'])",
        "b: set `neurons`: the fields ['units'] are not honoured (honoured: ['role', 'name', 'module', 'layers', "
        "'stack', 'component', 'leaf'])",
        "b: set `neurons`: it selects units, and this consumer tunes no unit sets (`units: none`)"]


def test_a_tuning_section_declares_the_gradient_readings_it_honours():
    fields = ["role", "module", "layers", "units", "of"]
    sets = {"mixed": "(module:k_proj & of:value) | (module:q_proj & units:[1] & of:grad)",
            "rows": "(module:k_proj & units:[0] & of:grad) | (module:q_proj & units:[1] & of:grad)",
            "one": "module:q_proj & units:[1] & of:grad"}
    b = AddressBook.from_mapping({"schema_version": 2, "name": "b", "sets": sets}, source="b")
    plain = TuningSupport(fields=frozenset(fields), units="unit-adapter")
    assert plain.check_book(b) == [
        "b: set `mixed`: it needs the gradient readings ['mixed-sets'], which this consumer does not honour "
        "(`gradients`: [])",
        "b: set `rows`: it needs the gradient readings ['union-masks'], which this consumer does not honour "
        "(`gradients`: [])"]
    doc = {"schema_version": 5, "kind": "support_record", "name": "tuner", "sections": {
        "tuning": {"fields": fields, "units": "unit-adapter", "gradients": ["mixed-sets", "union-masks"]}}}
    record = SupportRecord.from_mapping(doc)
    assert record.tuning.gradients == {"mixed-sets", "union-masks"} and record.check_book(b) == []
    assert record.to_mapping()["schema_version"] == 5 and SupportRecord.from_mapping(record.to_mapping()) == record
    assert SupportRecord.from_mapping({**doc, "sections": {"tuning": {"fields": fields}}}).to_mapping()[
        "schema_version"] == 2  # no `gradients`, no new schema
    with pytest.raises(ValueError, match="`gradients` needs support record schema 5, not 4"):
        SupportRecord.from_mapping({**doc, "schema_version": 4})
    with pytest.raises(ValueError, match=r"`gradients` names \['paths'\], which venngram does not define"):
        SupportRecord.from_mapping({**doc, "sections": {"tuning": {"gradients": ["paths"]}}})


def test_a_shared_book_is_judged_by_the_sets_a_consumer_uses(tmp_path):
    (tmp_path / "probes.yaml").write_text(yaml.safe_dump({"schema_version": 1, "name": "probes", "sets": {
        "probe": {"point": "resid_post"}, "top": {"role": "adapter", "layers": "-2:"}}}))
    shared = book({"tune": "@lift - @steer", "lift": "role:adapter", "steer": {"point": "resid_post", "layers": 3},
                   "upper": "@p.top"}, imports={"p": str(tmp_path / "probes.yaml")})
    tuning = TuningSupport(fields=frozenset({"role", "layers", "point"}))
    assert len(tuning.check_book(shared)) == 2  # `steer`, and the import's `probe`, select sites
    assert tuning.check_book(shared, sets=["lift"]) == []
    (only,) = tuning.check_book(shared, sets=["tune"])  # `tune` references `steer`
    assert only.startswith("b: set `steer`")
    assert tuning.check_book(shared, sets=["upper"]) == []  # the import's `top`, not its `probe`
    assert tuning.check_book(shared, sets=["p.probe"])[0].startswith("import `p`: ")
    with pytest.raises(ValueError, match=r"no set is named \['nope'\]"):
        tuning.check_book(shared, sets=["nope"])


def test_imported_books_are_checked_under_their_namespace(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"schema_version": 1, "name": "base",
                                                        "sets": {"probe": {"point": "resid_post"}}}))
    (tmp_path / "top.yaml").write_text(yaml.safe_dump({"schema_version": 1, "name": "top",
                                                       "imports": {"base": "./base.yaml"},
                                                       "sets": {"top": "role:adapter"}}))
    tuning = TuningSupport(fields=frozenset({"role", "point"}))
    (line,) = tuning.check_book(AddressBook.from_file(tmp_path / "top.yaml"))
    assert line.startswith("import `base`: ") and "selects a `site`" in line


def test_a_section_the_record_omits_is_a_contract_it_does_not_offer():
    record = SupportRecord.from_mapping(TUNER)
    assert record.check_treatment(object()) == ["treatment `?`: `tuner` declares no `treatments` section, so it "
                                                "offers no treatments contract"]
    steerer = as_record(Support(ops=frozenset({"add"}), name="steerer"))
    assert steerer.check_book(book({"x": "role:adapter"})) == [
        "b: `steerer` declares no `tuning` section, so it offers no tuning contract"]


def test_schema_1_records_read_as_a_treatments_section():
    record = SupportRecord.from_mapping({"schema_version": 1, "kind": "support_record", "name": "s", "ops": ["add"],
                                         "tokens": ["all", "prompt"]})
    assert set(record.sections) == {"treatments"} and record.treatments.tokens == frozenset({"all", "prompt"})
    assert record.to_mapping()["sections"]["treatments"]["tokens"] == ["all", "prompt"]


def test_unknown_sections_are_skipped_by_name_and_kept_as_written():
    doc = {**TUNER, "sections": {**TUNER["sections"], "attestation": {"signed": True},
                                 "acme.probes": {"heads": [3]}},
           "extensions": {"acme.probes": {"schema": "hub-model:acme/probe-support:schema.yaml"}}}
    with pytest.warns(UnknownSupportSectionWarning) as caught:
        record = SupportRecord.from_mapping(doc, source="r.yaml")
    messages = [str(w.message) for w in caught]
    assert any("`attestation` is skipped: this venngram does not know the section type" in m for m in messages)
    assert any("`acme.probes` is skipped: it is an extension (schema hub-model:acme/probe-support:schema.yaml)" in m
               for m in messages)
    assert set(record.sections) == {"tuning"} and record.skipped == {"attestation": {"signed": True},
                                                                     "acme.probes": {"heads": [3]}}
    assert record.to_mapping()["sections"]["acme.probes"] == {"heads": [3]}  # written back as it was read


def test_a_registered_extension_section_is_parsed(monkeypatch):
    from venngram import support

    monkeypatch.setattr(support, "_SECTIONS", dict(support._SECTIONS))
    register_support_section("acme.probes", lambda doc, source: frozenset(doc["heads"]))
    assert "acme.probes" in support_sections()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnknownSupportSectionWarning)
        record = SupportRecord.from_mapping({**TUNER, "sections": {"acme.probes": {"heads": [3, 5]}},
                                             "extensions": {"acme.probes": {"schema": "https://acme.example/s"}}})
    assert record.sections["acme.probes"] == frozenset({3, 5})
    for name in ("tuning", "probes", "Acme.probes"):
        with pytest.raises(ValueError, match="namespaced"):
            register_support_section(name, lambda doc, source: doc)
    with pytest.raises(ValueError, match="already registered"):
        register_support_section("acme.probes", lambda doc, source: doc)


def test_a_circuits_section_names_graphs_nodes_features_and_levels():
    record = SupportRecord.from_mapping({"schema_version": 9, "kind": "support_record", "name": "tracer", "sections": {
        "circuits": {"graphs": ["attribution"], "nodes": ["feature", "error", "embedding", "logit"],
                     "features": ["clt", "transcoder"], "levels": ["traced", "pruned"]}}})
    assert record.circuits == CircuitSupport(graphs=frozenset({"attribution"}),
                                             nodes=frozenset({"feature", "error", "embedding", "logit"}),
                                             features=frozenset({"clt", "transcoder"}),
                                             levels=frozenset({"traced", "pruned"}))
    assert SupportRecord.from_mapping(record.to_mapping()) == record and record.to_mapping()["schema_version"] == 9


def test_a_schema_8_record_reads_its_old_names_with_a_deprecation_warning():
    old = {"schema_version": 6, "kind": "support_record", "name": "old", "sections": {
        "steering": {"ops": ["add"]}, "circuits": {"graphs": ["attribution"], "evidence": ["traced"]}}}
    with venngram.deprecation.strict():
        with pytest.raises(VenngramDeprecationWarning, match="support record section `steering` is deprecated.*"
                                                             "use `treatments`"):
            SupportRecord.from_mapping(old)
        with pytest.raises(VenngramDeprecationWarning, match="`circuits.evidence` .*use `circuits.levels`"):
            SupportRecord.from_mapping({**old, "sections": {"circuits": old["sections"]["circuits"]}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VenngramDeprecationWarning)
        record = SupportRecord.from_mapping(old)
    assert record.treatments.ops == {"add"} and record.circuits.levels == {"traced"}
    written = record.to_mapping()  # written with the schema 9 names
    assert written["schema_version"] == 9 and set(written["sections"]) == {"treatments", "circuits"}
    assert written["sections"]["circuits"]["levels"] == ["traced"]


@pytest.mark.parametrize("version, sections, match", [
    (9, {"steering": {"ops": ["add"]}}, "named `treatments` from support record schema 9"),
    (9, {"circuits": {"evidence": ["traced"]}}, "`evidence` is named `levels` from support record schema 9"),
    (8, {"treatments": {"ops": ["add"]}}, "`treatments` needs support record schema 9, not 8 .*names it `steering`"),
    (8, {"circuits": {"levels": ["traced"]}}, "`levels` needs support record schema 9, not 8"),
    (8, {"tuning": {"units": "grad-mask"}}, "`units: grad-mask` needs support record schema 9, not 8"),
    (2, {"steering": {"ops": ["add"]}, "treatments": {"ops": ["add"]}}, "`treatments` needs support record schema 9"),
])
def test_a_name_from_the_other_side_of_schema_9_is_refused_by_name(version, sections, match):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VenngramDeprecationWarning)
        with pytest.raises(ValueError, match=match):
            SupportRecord.from_mapping({"schema_version": version, "kind": "support_record", "sections": sections})


def test_steering_cannot_be_registered_as_an_extension_section():
    with pytest.raises(ValueError, match="namespaced"):
        register_support_section("steering", lambda doc, source: doc)


GRAD_MASKER = {"schema_version": 9, "kind": "support_record", "name": "masker", "sections": {
    "tuning": {"fields": ["role", "name", "module", "layers", "units", "of"], "targets": ["param"],
               "units": "grad-mask"}}}


def test_a_grad_mask_consumer_takes_unit_sets_only_as_gradient_masks():
    record = SupportRecord.from_mapping(GRAD_MASKER)
    assert record.tuning.units == "grad-mask" and SupportRecord.from_mapping(record.to_mapping()) == record
    assert record.to_mapping()["schema_version"] == 9
    accepted = book({"rows": "module:q_proj & units:[0, 3] & of:grad",
                     "heads": {"module": "o_proj", "units": [1]},  # a unit set its users mask
                     "masked": "@heads & of:grad",
                     "thaw": "module:k_proj"}, schema_version=2)
    assert record.check_book(accepted) == []
    refusals = record.check_book(book({"values": {"module": "q_proj", "units": [0, 3]},
                                       "stated": "module:q_proj & units:[1] & of:value"}, schema_version=2))
    assert refusals == [
        "b: set `values`: it selects units as values (`module:q_proj & units:[0,3]`), and this consumer applies unit "
        "sets only as gradient masks (`units: grad-mask`), under `of: grad`",
        "b: set `stated`: it selects units as values (`module:q_proj & units:[1] & of:value`), and this consumer "
        "applies unit sets only as gradient masks (`units: grad-mask`), under `of: grad`"]
    none = SupportRecord.from_mapping({**GRAD_MASKER, "sections": {"tuning": {**GRAD_MASKER["sections"]["tuning"],
                                                                              "units": "none"}}})
    assert any("tunes no unit sets (`units: none`)" in r for r in none.check_book(accepted))


@pytest.mark.parametrize("doc, match", [
    ({**TUNER, "schema_version": 10}, "support record schema 10 is newer than this venngram reads"),
    ({**TUNER, "ops": ["add"]}, "contracts go under `sections`"),
    ({**TUNER, "sections": {}}, "maps each contract"),
    ({**TUNER, "sections": {"tuning": {"units": "lora"}}}, "`units` is one of"),
    ({**TUNER, "sections": {"tuning": {"fields": ["neuron"]}}}, "does not define"),
    ({**TUNER, "sections": {"circuits": {"evidence": ["guessed"]}}}, "does not define"),
    ({**TUNER, "schema_version": 9, "sections": {"circuits": {"levels": ["guessed"]}}}, "does not define"),
    ({**TUNER, "sections": {"steering": {"ops": ["add"], "speed": 1}}}, "unknown"),
    ({**TUNER, "sections": {"tuning": {"units": ["grad-mask"]}}}, "`units` is one of"),
    ({**TUNER, "extensions": {"probes": {"schema": "x"}}}, "not namespaced"),
    ({**TUNER, "extensions": {"acme.probes": {}}}, "gives the `schema`"),
])
def test_malformed_records_are_refused_by_name(doc, match):
    with pytest.raises(ValueError, match=match):
        SupportRecord.from_mapping(doc)


def test_conformance_checks_books_against_tuning_sections(tmp_path, monkeypatch):
    monkeypatch.setenv("VENNGRAM_CACHE", str(tmp_path / "cache"))
    src = tmp_path / "src"
    src.mkdir()
    (src / "lora.yaml").write_text(yaml.safe_dump({"schema_version": 1, "name": "lora",
                                                   "sets": {"top": "role:adapter & layers:-4:"}}))
    (src / "probe.yaml").write_text(yaml.safe_dump({"schema_version": 1, "name": "probe",
                                                    "sets": {"probe": {"point": "resid_post"}}}))
    (src / "tuner.yaml").write_text(yaml.safe_dump(TUNER))
    publish("local", str(tmp_path / "pub"), src, documents=[("address_book", "lora.yaml"),
                                                           ("address_book", "probe.yaml"),
                                                           ("support_record", "tuner.yaml")])
    location = f"local:{tmp_path / 'pub'}"
    tuner = load(f"{location}:tuner.yaml")
    assert isinstance(tuner, SupportRecord)
    steerer = Support(ops=frozenset({"add"}), name="steerer")  # offers no tuning contract: does not judge books
    report = check(location, supports=[tuner, steerer])
    results = {d.path: d.refusals for d in report.documents}
    assert results["lora.yaml"] == {"tuner": ()}
    assert set(results["probe.yaml"]) == {"tuner"} and len(results["probe.yaml"]["tuner"]) == 2
    assert not report.ok


def test_a_grad_mask_consumer_names_the_sets_it_masks_from_outside_the_book():
    record = SupportRecord.from_mapping(GRAD_MASKER)
    rows = book({"rows": {"module": "1", "units": [0, 2]}, "heads": {"module": "2", "units": [1]},
                 "both": "@rows | @heads"}, schema_version=2)
    refused = "it selects units as values (`module:1 & units:[0,2]`)"
    assert any(refused in r for r in record.check_book(rows, sets=["rows"]))  # a value use of a unit set
    assert record.check_book(rows, masked=["rows"]) == []  # the consumer's `@rows & of:grad`, outside the book
    assert record.check_book(rows, masked=["both"]) == []  # a mask reaches the sets it references
    assert record.tuning.check_book(rows, sets=["heads"], masked=["rows"]) == [
        "b: set `heads`: it selects units as values (`module:2 & units:[1]`), and this consumer applies unit sets "
        "only as gradient masks (`units: grad-mask`), under `of: grad`"]


def test_a_grad_mask_consumer_judges_a_set_by_each_use_not_once_per_book():
    record = SupportRecord.from_mapping(GRAD_MASKER)
    masked_inside = book({"rows": {"module": "1", "units": [0, 2]}, "rows_grad": "@rows & of:grad",
                          "thaw": "@rows | module:k_proj"}, schema_version=2)
    assert record.check_book(masked_inside) == []  # the book's own reference makes `rows` a mask
    assert record.check_book(masked_inside, sets=["rows_grad"]) == []
    value_use = record.check_book(masked_inside, sets=["rows"])  # the caller uses `@rows` as values
    assert len(value_use) == 1 and "set `rows`: it selects units as values" in value_use[0]
    through = record.check_book(masked_inside, sets=["thaw"])  # a value use reaches `rows` by reference
    assert len(through) == 1 and "set `rows`: it selects units as values" in through[0]
    assert record.check_book(masked_inside, sets=["rows_grad"], masked=["rows"]) == []
