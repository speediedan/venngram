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
"""``CITATION.cff`` stays valid for Zenodo's import, and the post-release helper records each release's DOIs."""
import difflib
import importlib.util
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOI = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")


def helper():
    spec = importlib.util.spec_from_file_location("update_citation", ROOT / "scripts/update_citation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_citation(text):
    cff = yaml.safe_load(text)
    assert cff["cff-version"] == "1.2.0" and cff["type"] == "software" and cff["title"] == "venngram"
    assert cff["message"] and cff["abstract"] and cff["license"] == "Apache-2.0"
    assert all(a["family-names"] and a["given-names"] for a in cff["authors"])
    for entry in cff.get("identifiers", []):
        assert entry["type"] == "doi" and DOI.match(entry["value"]) and entry["description"], entry
    return cff


def record(version, doi, concept="10.5281/zenodo.100", date="2026-12-10"):
    return {"id": doi.rpartition(".")[2], "doi": doi, "conceptdoi": concept,
            "metadata": {"version": f"v{version}", "publication_date": date}}


def unreleased():
    """``CITATION.cff`` and the README as they were before the first release recorded its DOIs in them."""
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    citation = re.sub(r"^(version|date-released): .*\n", "", citation, flags=re.M)
    citation = re.sub(r"^identifiers:\n(?:[ ].*\n)+", "", citation, flags=re.M)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"^\n\[!\[DOI\]\(.*\n", "", readme, count=1, flags=re.M)
    readme = re.sub(r"^    doi       = \{.*\n    url       = \{.*\}$",
                    "    url       = {https://github.com/speediedan/venngram}", readme, count=1, flags=re.M)
    return citation, readme


def test_the_citation_file_is_valid_and_the_readme_has_its_markers():
    check_citation((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.count(helper().BADGE_MARK) == readme.count(helper().BIBTEX_MARK) == 1
    assert "## Citing venngram" in readme


def test_the_recorded_release_is_complete():
    h = helper()
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    cff, concept = check_citation(citation), h.concept_of(citation)
    latest = cff["identifiers"][-1]
    assert latest["description"] == f"venngram (v{cff['version']})"
    assert h.update_citation(citation, cff["version"], str(cff["date-released"]), latest["value"], concept) == citation
    assert h.update_readme(readme, concept) == readme


def test_releases_record_their_dois_once_and_the_first_fills_in_the_readme():
    h = helper()
    citation, readme = unreleased()
    version, date, doi, concept = h.released(record("0.1.0", "10.5281/zenodo.101"))
    first = h.update_citation(citation, version, date, doi, concept)
    cff = check_citation(first)
    assert cff["version"] == "0.1.0" and str(cff["date-released"]) == "2026-12-10"
    assert [e["value"] for e in cff["identifiers"]] == ["10.5281/zenodo.100", "10.5281/zenodo.101"]
    assert h.concept_of(first) == concept
    assert h.update_citation(first, version, date, doi, concept) == first
    second = h.update_citation(first, *h.released(record("0.1.1", "10.5281/zenodo.102", date="2027-01-05")))
    cff = check_citation(second)
    assert cff["version"] == "0.1.1" and [e["description"] for e in cff["identifiers"]] == [
        "venngram (all versions)", "venngram (v0.1.0)", "venngram (v0.1.1)"]
    filled = h.update_readme(readme, concept)
    assert h.update_readme(filled, concept) == filled
    changed = [line for line in difflib.unified_diff(readme.splitlines(), filled.splitlines(), lineterm="", n=0)
               if line[:1] in "+-" and line[:3] not in ("+++", "---")]
    assert changed == ["+", "+[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.100-007ec6.svg)]"
                       "(https://doi.org/10.5281/zenodo.100)",
                       "-    url       = {https://github.com/speediedan/venngram}",
                       "+    doi       = {10.5281/zenodo.100},", "+    url       = {https://doi.org/10.5281/zenodo.100}"]


def test_a_record_under_another_concept_is_refused():
    h = helper()
    citation, _ = unreleased()
    first = h.update_citation(citation, *h.released(record("0.1.0", "10.5281/zenodo.101")))
    try:
        h.update_citation(first, *h.released(record("0.1.1", "10.5281/zenodo.202", concept="10.5281/zenodo.200")))
    except SystemExit as err:
        assert "concept DOI 10.5281/zenodo.100" in str(err)
    else:
        raise AssertionError("a second concept DOI was accepted")
