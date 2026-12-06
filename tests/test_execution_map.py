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
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from venngram import AddressBook, ParamSpace, select
from venngram.address import parse, to_mapping, to_string
from venngram.errors import AddressError, AddressUnresolvable, OlderSchemaError
from venngram.maps import LayerVisit, MapStructure, from_document
from venngram.maps.drafter import map_document
from venngram.maps.verification import check_execution

MAP = Path(__file__).resolve().parents[1] / "registry/candidates/inkling2_mini.yaml"


@pytest.fixture
def document():
    return yaml.safe_load(MAP.read_text(encoding="utf-8"))


def test_inkling_map_resolves_layer_visits_in_forward_order(document):
    cmap = from_document(document)
    execution = cmap.execution
    visits = [(i, 1) for i in range(6)]
    visits += [(i, p) for p in (1, 2, 3) for i in range(6, 18)]
    visits += [(i, 1) for i in range(18, 24)]
    assert execution.visits == tuple(LayerVisit(i, p, step) for step, (i, p) in enumerate(visits))
    assert len(execution.resolve("point:state.active")) == 48
    active = execution.resolve("point:state.active & layers:12")
    assert [s.call_index for s in active] == [0, 1, 2]
    assert [s.visit.step for s in active] == [12, 24, 36]
    assert len({s.module for s in active}) == 1
    assert from_document(map_document(cmap)).execution == execution
    assert cmap.sublayers == ()


def test_executed_layers_keep_one_copy_of_their_parameters(document):
    cmap = from_document(document)
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.q_proj = nn.Module()
    layer.self_attn.q_proj.linear = nn.Linear(4, 4, bias=False)
    model.model.language_model.layers = nn.ModuleList([nn.Module() for _ in range(24)])
    model.model.language_model.layers[12] = layer
    names = dict(model.named_parameters())
    space = ParamSpace(list(names), structure=MapStructure(model, cmap, prefix=""))
    (name,) = select("component:attn.q & layers:12", space)
    assert names[name] is layer.self_attn.q_proj.linear.weight
    assert len(cmap.execution.resolve("point:state.active & layers:12")) == 3
    with pytest.raises(AddressUnresolvable, match="Shared parameters"):
        select("component:attn.q & layers:12 & passes:2", space)
    assert check_execution(cmap, model).status == "failed"   # this test model has no hook modules beyond the layers


def test_messages_use_their_modules_own_call_indices(document):
    execution = from_document(document).execution
    gate, = execution.resolve("point:message.gated.q & layers:12 & passes:3")
    raw, = execution.resolve("point:message.raw.q & layers:12 & passes:3")
    bank, = execution.resolve("point:message.bank.1 & layers:12 & passes:3")
    assert gate.call_index == 1
    assert raw.call_index == bank.call_index == 18
    assert raw.module == bank.module == "model.language_model.message_input"
    assert raw.visit == gate.visit == bank.visit == LayerVisit(12, 3, 36)
    with pytest.raises(AddressUnresolvable, match="no pass 1"):
        execution.resolve("point:message.raw.q & layers:12 & passes:1")
    with pytest.raises(AddressUnresolvable, match="no pass 2"):
        execution.resolve("point:state.active & layers:[12, 20] & passes:2")
    with pytest.raises(AddressUnresolvable, match="no pass 2"):
        execution.resolve("point:state.completed.2 & layers:12 & passes:2")


def test_site_paths_select_the_named_state_and_token(document):
    execution = from_document(document).execution
    hidden = torch.arange(12).reshape(1, 4, 3)
    blocks = torch.arange(36).reshape(1, 4, 3, 3)
    args = hidden, blocks
    entering, = execution.resolve("point:state.enter & layers:13 & passes:2")
    completed, = execution.resolve("point:state.completed.2 & layers:13 & passes:2")
    mixed, = execution.resolve("point:attn.mix.k & layers:17 & passes:3")
    final, = execution.resolve("point:state.final_mix")
    assert entering.hook == completed.hook == "input"
    assert torch.equal(entering.read(args, token=1), hidden[:, 1])
    assert torch.equal(completed.read(args, token=-1), blocks[:, -1, 2])
    assert torch.equal(mixed.read((hidden, hidden + 1, hidden + 2), token=0), hidden[:, 0] + 1)
    assert final.visit is None and final.call_index == 0


def test_book_sets_keep_passes_and_allow_set_algebra(document):
    expr = parse("point:state.enter & layers:12 & passes:2")
    assert parse(to_mapping(expr)) == parse(to_string(expr)) == expr
    sets = {"entered": to_mapping(expr), "active": "point:state.active & layers:12"}
    book = AddressBook.from_mapping({"schema_version": 14, "sets": sets})
    execution = from_document(document).execution
    resolved = execution.resolve("(@active & passes:2) | @entered", book.sets())
    assert {s.point for s in resolved} == {"state.enter", "state.active"}
    assert all(s.visit == LayerVisit(12, 2, 24) for s in resolved)
    with pytest.raises(AddressUnresolvable, match="expected 2"):
        execution.resolve({"point": "state.final_mix", "expect": 2})


@pytest.mark.parametrize("target", [
    "features:sae & point:resid_post & layers:[12] & units:[5] & passes:2",
    "point:resid_post & layers:[12] & units:[5] & passes:2",
    "layers:[12] & units:[5] & passes:2",
    "@loop",
])
def test_treatment_rejects_execution_passes_in_its_target(target):
    book = {"schema_version": 14, "sets": {"target": target,
            "loop": "point:resid_post & layers:[12] & units:[5] & passes:2"}, "treatments": {
                "edit": {"model": {"id": "example/model", "revision": "pinned"}, "stages": [{"site": "resid_post",
                         "ops": [{"op": "add", "target": {"set": "target"}, "value": {"dose": 1.0}}]}]}}}
    with pytest.raises(AddressError, match=r"set `target` uses `passes`"):
        AddressBook.from_mapping(book)


def test_treatment_rejects_execution_passes_in_a_path_waypoint():
    book = {"schema_version": 14,
            "sets": {"p": {"path": ["component:embed", "point:state.active & layers:12 & passes:2"]}},
            "treatments": {"cut": {"model": {"id": "example/model", "revision": "pinned"},
                                   "gradients": [{"op": "stop", "target": {"set": "p"}}]}}}
    with pytest.raises(AddressError, match=r"set `p` uses `passes`"):
        AddressBook.from_mapping(book)


def test_invalid_map_timeline_is_refused(document):
    with pytest.raises(OlderSchemaError, match="component map is schema 6, older"):
        from_document({**document, "schema_version": 6})
    corrupt = deepcopy(document)
    corrupt["execution"]["loops"].append({"start": 10, "stop": 13, "passes": 2})
    with pytest.raises(ValueError, match="disjoint"):
        from_document(corrupt)
    corrupt = deepcopy(document)
    corrupt["execution"]["sites"]["message.raw.k"]["first_pass"] = 3
    with pytest.raises(ValueError, match="inconsistent call timeline"):
        from_document(corrupt)


class Looped(nn.Module):
    """Four weight layers; layers 1 and 2 run three passes, and from the second pass a shared message module runs before
    each of them, outside the layer's own call."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(4))
        self.message = nn.Linear(4, 4)
        self.final = nn.Linear(4, 4)

    def forward(self, x):
        x = self.layers[0](x)
        for loop_pass in range(3):
            for layer in self.layers[1:3]:
                if loop_pass:
                    x = x + self.message(x)
                x = layer(x)
        return self.final(self.layers[3](x))


LOOPED = {"schema_version": 7, "architecture": "Looped", "kinds": {"activation": {"output": "tensor"}},
          "components": {"blocks.{i}": {"module": "layers.{i}", "kind": "block"},
                         "message": {"module": "message", "kind": "activation"},
                         "final": {"module": "final", "kind": "activation"}},
          "execution": {"depth": 4, "loops": [{"start": 1, "stop": 3, "passes": 3}], "sites": {
              "state.active": {"module": "layers.{i}", "output": [], "layers": "0:4"},
              "state.enter": {"module": "layers.{i}", "input": [0], "layers": "0:4"},
              "message": {"module": "message", "output": [], "layers": "1:3", "first_pass": 2},
              "message.in": {"module": "message", "input": [0], "layers": "1:3", "first_pass": 2},
              "final": {"module": "final", "output": []}}}}


def forward(model):
    model(torch.ones(1, 4))


def test_the_call_order_check_passes_a_looped_map_whose_timeline_the_forward_runs():
    cmap = from_document(deepcopy(LOOPED))
    result = check_execution(cmap, Looped(), forward)
    assert result.status == "passed", result.problems
    assert result.note.endswith("13 calls observed")   # 8 layer visits, 4 messages and the final call
    assert check_execution(cmap, Looped()).status == "passed"   # without a forward, the static checks alone


def test_the_call_order_check_names_the_first_of_two_swapped_call_indices():
    """Only `message` is swapped; `message.in` binds the same module's calls correctly, and must not mask it."""
    cmap = from_document(deepcopy(LOOPED))
    sites = list(cmap.execution.sites)
    a, b = (i for i, s in enumerate(sites) if s.point == "message" and s.visit.pass_number == 2)
    sites[a], sites[b] = (replace(sites[a], call_index=sites[b].call_index),
                          replace(sites[b], call_index=sites[a].call_index))
    swapped = replace(cmap, execution=replace(cmap.execution, sites=tuple(sites)))
    result = check_execution(swapped, Looped(), forward)
    assert result.status == "failed"
    assert [str(p) for p in result.problems] == [
        "message: `message` call 0 is bound at layer 2 pass 2, the forward ran it at layer 1 pass 2"]


@pytest.mark.parametrize("edit, problem", [
    (lambda d: d["execution"]["loops"][0].update(passes=2),
     "execution: visit 5 declares layer 3 pass 1, the forward ran layer 1 pass 3"),
    (lambda d: [d["execution"]["sites"][p].update(first_pass=1) for p in ("message", "message.in")],
     "message: `message` call 0 is bound at layer 1 pass 1, the forward ran it at layer 1 pass 2"),
    (lambda d: [d["execution"]["sites"][p].update(layers="1:2") for p in ("message", "message.in")],
     "message: `message` call 1 is bound at layer 1 pass 3, the forward ran it at layer 2 pass 2"),
    (lambda d: d["execution"]["sites"]["state.enter"].update(input=[1]),
     "layers.0: call 0: `state.enter` path [1] fails: IndexError: tuple index out of range"),
    (lambda d: d["execution"]["sites"]["final"].update(output=[0, 0, 0]),
     "final: call 0: `final` path [0, 0, 0] fails: IndexError"),
], ids=["fewer passes", "message from the first pass", "message at one layer", "input path", "output path"])
def test_the_call_order_check_refuses_a_timeline_the_forward_does_not_run(edit, problem):
    document = deepcopy(LOOPED)
    edit(document)
    result = check_execution(from_document(document), Looped(), forward)
    assert result.status == "failed"
    assert str(result.problems[0]).startswith(problem), result.problems


def test_a_forward_that_fails_fails_the_call_order_check():
    def broken(model):
        raise RuntimeError("no inputs")

    result = check_execution(from_document(deepcopy(LOOPED)), Looped(), broken)
    assert result.status == "failed" and "the forward failed: RuntimeError: no inputs" in str(result.problems[0])
