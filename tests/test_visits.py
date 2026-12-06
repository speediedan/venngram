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
"""Stages bound to one execution visit, the ``low_rank_map`` operand and the ``low_rank_affine`` op, and operand
sidecars in a manifest."""
import re
from pathlib import Path

import pytest
import torch
import yaml

from venngram import AddressBook
from venngram.errors import AddressError, AddressUnresolvable
from venngram.manifest import build_manifest
from venngram.maps import from_document, load_component_map
from venngram.operands import write_operands
from venngram.ops import check_ops, check_support, op_cases, Support
from venngram.store import load
from venngram.support import SupportRecord
from venngram.treatment import compose, Treatment, Visit

MODEL = {"id": "example/looped", "revision": "abc123"}
EDIT = {"basis": "raw", "low_rank_map": {"down": {"values": [1.0, 0.0, 2.0], "shape": [3, 1]},
                                         "up": {"values": [0.5, -1.0, 0.0], "shape": [1, 3]}}}
VISIT = {"layers": [1], "passes": 3}
SETS = {"one": "point:state.active & layers:[1] & units:[5]", "two": "point:state.active & layers:[2] & units:[7]",
        "every": "point:state.active & units:[5]", "late": "point:state.active & layers:-1: & units:[5]",
        "per_layer": {"point": "state.active", "units": {1: [5], 2: [6]}}, "both": "@one | @two",
        "less": "@both - @two", "grad": "point:state.active & layers:[1] & units:[5] & of:grad",
        "pass": "point:state.active & layers:[1] & units:[5] & passes:3"}
BOOK = AddressBook.from_mapping({"schema_version": 14, "name": "b", "portability": "checkpoint",
                                 "applies_to": {"models": [MODEL]}, "sets": SETS})
LOOPED = from_document({"schema_version": 7, "architecture": "Looped", "kinds": {}, "components": {
    "blocks.{i}": {"module": "layers.{i}", "kind": "block"}},
    "execution": {"depth": 4, "loops": [{"start": 1, "stop": 3, "passes": 3}], "sites": {
        "state.active": {"module": "layers.{i}", "output": [], "layers": "0:4"}}}}).execution


def treatment(*stages, operands=None, name="t"):
    body = {"model": MODEL, "operands": operands or {"edit": EDIT}, "stages": list(stages)}
    return Treatment.from_mapping(body, BOOK, name=name, source=name)


def stage(*ops, visit=VISIT, site="state.active", **rest):
    return {"site": site, **({"visit": visit} if visit is not None else {}), **rest, "ops": list(ops)}


AFFINE = {"op": "low_rank_affine", "operand": "edit"}


def add(target, dose=1.0):
    return {"op": "add", "target": {"set": target}, "value": {"dose": dose}}


def scale(target, dose=2.0):
    return {"op": "scale", "target": {"set": target}, "value": {"dose": dose}}


def test_a_visit_bound_stage_resolves_to_its_calls_and_round_trips():
    t = treatment(stage(AFFINE, tokens="last"), stage(AFFINE, visit={"layers": [2, 1], "passes": 2}),
                  stage(AFFINE, visit=None))
    bound, several, every = t.stages
    (site,) = bound.execution_sites(LOOPED)
    assert (site.module, site.call_index, site.visit.layer, site.visit.pass_number) == ("layers.1", 2, 1, 3)
    assert [(s.module, s.call_index) for s in several.execution_sites(LOOPED)] == [("layers.1", 1), ("layers.2", 1)]
    assert every.visit is None and "visit" not in every.to_mapping()
    with pytest.raises(AddressError, match="applies at every call"):
        every.execution_sites(LOOPED)
    again = Treatment.from_mapping(yaml.safe_load(yaml.safe_dump(t.to_mapping())), BOOK, name="t", source="t")
    assert again == t and again.to_mapping()["stages"][0]["visit"] == VISIT


def test_a_stage_on_the_inkling_map_binds_layer_fifteens_third_run():
    cmap = load_component_map(Path(__file__).resolve().parents[1] / "registry/candidates/inkling2_mini.yaml")
    (bound,) = treatment(stage(AFFINE, visit={"layers": [15], "passes": 3})).stages
    (site,) = bound.execution_sites(cmap.execution)
    assert (site.module, site.call_index, site.hook) == ("model.language_model.layers.15", 2, "output")
    assert (site,) == cmap.execution.resolve("point:state.active & layers:15 & passes:3")


@pytest.mark.parametrize("change, match", [
    ({"visit": {"layers": [1], "passes": 4}}, "no pass 4"), ({"visit": {"layers": [0, 1], "passes": 2}}, "no pass 2"),
    ({"site": "state.enter"}, "no point"),
])
def test_a_visit_the_execution_map_lacks_is_refused(change, match):
    (bound,) = treatment({**stage(AFFINE), **change}).stages
    with pytest.raises(AddressUnresolvable, match=match):
        bound.execution_sites(LOOPED)


@pytest.mark.parametrize("visit", [None, {}, {"layers": [1]}, {"passes": 2}, {"layers": [], "passes": 2},
                                   {"layers": 1, "passes": 2}, {"layers": "1:3", "passes": 2},
                                   {"layers": [-1], "passes": 2}, {"layers": [1, 1], "passes": 2},
                                   {"layers": [True], "passes": 2},
                                   {"layers": [1], "passes": 0}, {"layers": [1], "passes": True},
                                   {"layers": [1], "passes": [1, 2]}, {"layers": [1], "passes": 2, "step": 3}])
def test_a_malformed_visit_is_refused(visit):
    with pytest.raises(AddressError, match=re.escape("`visit` is {layers: [<weight layer>, ...]")):
        treatment({"site": "state.active", "visit": visit, "ops": [AFFINE]})


def test_a_visit_bound_target_stays_within_the_visits_layers():
    for target in ("one", "every", "less"):  # `less` composes a set at layer 2 away
        treatment(stage(add(target)))
    treatment(stage(add("per_layer"), visit={"layers": [1, 2], "passes": 2}))
    for target in ("two", "per_layer", "both"):
        with pytest.raises(AddressError, match=r"members at layers \[2\], which the stage's `visit`"):
            treatment(stage(add(target)))
    with pytest.raises(AddressError, match="depend on the model's depth"):
        treatment(stage(add("late")))
    with pytest.raises(AddressError, match=r"set `pass` uses `passes`. A treatment binds a pass on its stage"):
        treatment(stage(add("pass")))


def test_a_consumer_declares_that_it_binds_a_pass():
    bound, free = treatment(stage(AFFINE)), treatment(stage(AFFINE, visit=None))
    plain = Support(frozenset({"low_rank_affine"}))
    (refusal,) = check_support(bound, plain)
    assert "stage 0 (state.active)" in refusal and "pass 3 of layers [1]" in refusal and "`passes` is false" in refusal
    assert check_support(free, plain) == []
    assert check_support(bound, Support(frozenset({"low_rank_affine"}), passes=True)) == []
    doc = {"schema_version": 10, "kind": "support_record", "name": "r", "sections": {
        "treatments": {"ops": ["low_rank_affine"], "passes": True}}}
    record = SupportRecord.from_mapping(doc)
    assert record.check_treatment(bound) == [] and record.to_mapping()["sections"]["treatments"]["passes"] is True
    assert SupportRecord.from_mapping(record.to_mapping()) == record
    with pytest.raises(ValueError, match="`passes` is true or false"):
        Support.from_mapping({"ops": ["add"], "passes": ["all"]})


def test_stages_at_different_visits_compose_apart_and_overlapping_ones_must_commute():
    third, second = treatment(stage(add("one")), name="a"), treatment(
        stage(scale("one"), visit={"layers": [1], "passes": 2}), name="b")
    apart = compose([third, second])  # an add and a scale of one unit do not commute, but share no call
    assert [(s.visit, len(s.ops)) for s in apart] == [(Visit((1,), 3), 1), (Visit((1,), 2), 1)]
    (joined,) = compose([third, treatment(stage(add("one", 2.0)), name="c")])
    assert joined.visit == Visit((1,), 3) and joined.unit_doses("add") == {(1, 5): 3.0}
    every = treatment(stage(scale("one"), visit=None), name="d")
    for pair in ([third, every], [every, third]):
        with pytest.raises(AddressError, match="does not commute"):
            compose(pair)
    assert [s.visit for s in compose([third, every], ordered=True)] == [Visit((1,), 3), None]


def test_composition_keeps_the_order_a_treatment_gives_overlapping_stages():
    first = treatment(stage(add("one"), visit=None), name="a")
    then = treatment(stage(add("one")), stage(add("one"), visit=None), name="b")
    composed = compose([first, then])
    # joining b's second stage to a's would run it before b's own first stage
    assert [(s.visit, [b.treatment.name for b in s.ops]) for s in composed] == [
        (None, ["a"]), (Visit((1,), 3), ["b"]), (None, ["b"])]


def apply_affine(x, parts, shape):
    """An implementation of the op's stated meaning, independent of the one the vectors were computed with."""
    d, r = shape
    down, up = parts["down"].reshape(d, r), parts["up"].reshape(r, d)
    mean, scale_ = parts.get("mean", torch.zeros(d)), parts.get("scale", torch.ones(d))
    return x + scale_ * ((x - mean) / scale_ @ down @ up) + parts.get("bias", torch.zeros(d))


def test_the_low_rank_affine_vectors_agree_with_autograd_and_catch_a_wrong_implementation():
    def evaluate(case, fn=apply_affine):
        t = {k: torch.tensor(v, dtype=torch.float64) for k, v in case.inputs.items()}
        x = t.pop("x").requires_grad_()
        shape = [int(i) for i in t.pop("shape")]
        g = t.pop("g", None)
        out = fn(x, t, shape)
        if g is not None:
            out.backward(g)
        return {"value": out.tolist(), **({"grad_x": x.grad.tolist()} if g is not None else {})}

    assert len(op_cases("low_rank_affine")) == 5 and check_ops(evaluate, op="low_rank_affine") == []
    wrong = {"drops the bias": lambda x, p, s: apply_affine(x, {k: v for k, v in p.items() if k != "bias"}, s),
             "ignores the normalization": lambda x, p, s: apply_affine(
                 x, {k: v for k, v in p.items() if k not in ("mean", "scale")}, s),
             "does not scale back": lambda x, p, s: x + (apply_affine(x, p, s) - x - p.get("bias", 0)) / p.get(
                 "scale", 1) + p.get("bias", 0),
             "swaps the factors": lambda x, p, s: apply_affine(x, {**p, "down": p["up"], "up": p["down"]}, s),
             "detaches the edit": lambda x, p, s: x + (apply_affine(x, p, s) - x).detach()}
    for what, fn in wrong.items():
        assert check_ops(lambda case, fn=fn: evaluate(case, fn), op="low_rank_affine"), what


def test_a_low_rank_map_round_trips_and_loads_its_parts():
    edit = {**EDIT, "low_rank_map": {**EDIT["low_rank_map"], "bias": {"values": [0.0, 1.0, 0.0], "shape": [3]},
                                     "scale": {"values": [1.0, 2.0, 4.0], "shape": [3]}}}
    operand = treatment(stage(AFFINE), operands={"edit": edit}).operands["edit"]
    assert (operand.kind, operand.shape, operand.basis) == ("low_rank_map", (3, 1), "raw")
    assert operand.to_mapping() == edit
    parts = operand.load_parts()
    assert list(parts) == ["down", "up", "bias", "scale"] and parts["up"] == ((0.5, -1.0, 0.0), (1, 3))
    with pytest.raises(AddressError, match="load_parts"):
        operand.load()
    assert hash(operand)


@pytest.mark.parametrize("edit, match", [
    ({"low_rank_map": EDIT["low_rank_map"]}, "must declare its `basis`"),
    ({"basis": "raw", "low_rank_map": {"down": EDIT["low_rank_map"]["down"]}}, "at least `down` and `up`"),
    ({**EDIT, "low_rank_map": {**EDIT["low_rank_map"], "gate": {"values": [1.0], "shape": [1]}}}, "a low-rank map is"),
    ({**EDIT, "shape": [3, 1]}, "a low-rank map is"),
    ({**EDIT, "low_rank_map": {**EDIT["low_rank_map"], "up": {"values": [1.0, 2.0, 3.0], "shape": [3, 1]}}},
     "shapes are"),
    ({**EDIT, "low_rank_map": {**EDIT["low_rank_map"], "bias": {"values": [1.0], "shape": [1]}}}, "shapes are"),
    ({**EDIT, "low_rank_map": {**EDIT["low_rank_map"], "scale": {"values": [1.0, 0.0, 1.0], "shape": [3]}}},
     "not zero"),
    ({**EDIT, "low_rank_map": {**EDIT["low_rank_map"], "bias": {"values": [1.0, 0.0, 1.0], "shape": [3],
                                                                "basis": "other"}}}, "part `bias` has unknown keys"),
])
def test_a_malformed_low_rank_map_is_refused(edit, match):
    with pytest.raises(AddressError, match=match):
        treatment(stage(AFFINE), operands={"edit": edit})


def test_operand_kinds_are_not_interchangeable():
    vector = {"values": [1.0, 0.0, 0.0], "shape": [3], "basis": "raw"}
    plane = {"values": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "shape": [3, 3], "basis": "raw"}
    for operand in (vector, plane):
        with pytest.raises(AddressError, match="is not a low_rank_map operand"):
            treatment(stage(AFFINE), operands={"edit": operand})
    with pytest.raises(AddressError, match=r"\(a low-rank map\) of shape \[3, 1\] is not a vector or subspace operand"):
        treatment(stage({"op": "reject", "operand": "edit"}))


def test_a_published_treatment_arrives_with_its_operand_sidecars(tmp_path):
    (tmp_path / "ops").mkdir()
    sha = write_operands(tmp_path / "ops/edit.safetensors", {
        "A": ([1.0, 0.0, 2.0], [3, 1]), "B": ([0.5, -1.0, 0.0], [1, 3]), "s": ([1.0, 0.0, 1.0], [3])})
    direction = write_operands(tmp_path / "ops/dirs.safetensors", {"u": ([1.0, 0.0, 0.0], [3])})

    def ref(file, key, shape, sha):
        return {"file": f"ops/{file}.safetensors", "key": key, "sha256": sha, "shape": shape}

    parts = {"down": ref("edit", "A", [3, 1], sha), "up": ref("edit", "B", [1, 3], sha)}
    operands = {"edit": {"basis": "raw", "low_rank_map": parts},
                "u": {**ref("dirs", "u", [3], direction), "basis": "raw"},
                "bad": {"basis": "raw", "low_rank_map": {**parts, "scale": ref("edit", "s", [3], sha)}}}
    (tmp_path / "book.yaml").write_text(yaml.safe_dump({
        "schema_version": 14, "name": "b", "sets": {"a": "role:adapter"}, "treatments": {"t": {
            "model": MODEL, "operands": operands, "stages": [stage(AFFINE, {"op": "reject", "operand": "u"})]}}}))
    manifest = build_manifest(tmp_path, [("address_book", "book.yaml")])
    by_path = {e.path: e for e in manifest.documents}
    assert set(by_path) == {"book.yaml", "ops/edit.safetensors", "ops/dirs.safetensors"}
    assert set(by_path["book.yaml"].needs) == {"ops/edit.safetensors", "ops/dirs.safetensors"}
    assert by_path["ops/edit.safetensors"].kind == "operands" and by_path["ops/edit.safetensors"].sha256 == sha
    manifest.write(tmp_path)
    fetched = load(f"local:{tmp_path}:book.yaml").treatments["t"]
    assert fetched.operands["u"].load(fetched.base_dir) == ((1.0, 0.0, 0.0), (3,))
    assert fetched.operands["edit"].load_parts(fetched.base_dir)["down"] == ((1.0, 0.0, 2.0), (3, 1))
    with pytest.raises(AddressError, match="not zero"):
        fetched.operands["bad"].load_parts(fetched.base_dir)
