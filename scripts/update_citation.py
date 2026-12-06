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
"""Record a release's Zenodo DOIs in ``CITATION.cff`` (and, on the first release, in the README).

Publishing a GitHub release makes Zenodo's GitHub integration archive the tag and mint a version DOI, within a minute
or so; the first release also mints the concept DOI that resolves to the latest version. Run this after each release,
from a checkout of ``main``, and commit what it changes::

    python scripts/update_citation.py --record 1234567   # the first release: the new record's id (or its DOI)
    python scripts/update_citation.py                    # every later release: found through the recorded concept

It sets ``version`` and ``date-released``, adds the concept DOI (once) and the version DOI under ``identifiers``, and
the first time fills in the README's DOI badge and the BibTeX entry's DOI at their ``citation:`` markers. It is
idempotent: a second run changes nothing. ``--dry-run`` prints the result instead of writing it.
"""
import argparse
import json
import re
import runpy
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://zenodo.org/api/records"
NAME = "venngram"
ALL_VERSIONS = f"{NAME} (all versions)"
DOI = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")
BADGE_MARK = "<!-- citation:badge"
BIBTEX_MARK = "<!-- citation:bibtex"


def _get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "venngram-citation"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _record_id(ref: str) -> str:
    """A record id from an id, a DOI (``10.5281/zenodo.N``) or a record URL."""
    found = re.search(r"(\d+)\s*$", ref.strip().rstrip("/"))
    if found is None:
        raise SystemExit(f"cannot read a Zenodo record id from {ref!r}")
    return found.group(1)


def fetch_record(ref: str) -> dict:
    """The record ``ref`` names (an id, DOI or URL)."""
    return _get(f"{API}/{_record_id(ref)}")


def fetch_latest(concept_doi: str) -> dict | None:
    """The most recent version under a concept DOI, or ``None`` if Zenodo lists none yet."""
    hits = _get(f"{API}?q=conceptrecid:{_record_id(concept_doi)}&sort=mostrecent&size=1&all_versions=true")
    found = hits.get("hits", {}).get("hits", [])
    return found[0] if found else None


def released(record: dict) -> tuple[str, str, str, str]:
    """A record's (version without a leading ``v``, publication date, version DOI, concept DOI)."""
    meta = record.get("metadata", {})
    version, doi, concept = str(meta.get("version", "")).removeprefix("v"), record.get("doi"), record.get("conceptdoi")
    if not (version and doi and concept and DOI.match(doi) and DOI.match(concept)):
        raise SystemExit(f"record {record.get('id')} lacks a version, a DOI or a concept DOI")
    return version, str(meta.get("publication_date", "")), doi, concept


def concept_of(citation: str) -> str | None:
    """The concept DOI ``CITATION.cff`` records, if any."""
    found = re.search(rf'description: "{re.escape(ALL_VERSIONS)}"\n\s+type: doi\n\s+value: (\S+)', citation)
    return found.group(1) if found else None


def _identifier(description: str, doi: str) -> str:
    return f'  - description: "{description}"\n    type: doi\n    value: {doi}\n'


def _set_field(text: str, key: str, value: str, before: str) -> str:
    line = f"{key}: {value}\n"
    if re.search(rf"^{key}: .*$", text, flags=re.M):
        return re.sub(rf"^{key}: .*\n", line, text, count=1, flags=re.M)
    return text.replace(f"\n{before}:", f"\n{line}{before}:", 1)


def update_citation(text: str, version: str, date: str, doi: str, concept: str) -> str:
    """``CITATION.cff`` with ``version``, its date and its DOIs recorded (the concept DOI listed first)."""
    text = _set_field(text, "version", version, "license")
    if date:
        text = _set_field(text, "date-released", date, "license")
    if "\nidentifiers:\n" not in text:
        text = text.replace("\nlicense:", "\nidentifiers:\nlicense:", 1)
    entries = ""
    if concept_of(text) is None:
        entries += _identifier(ALL_VERSIONS, concept)
    elif concept_of(text) != concept:
        raise SystemExit(f"CITATION.cff records concept DOI {concept_of(text)}, the record's is {concept}")
    if f"value: {doi}\n" not in text:
        entries += _identifier(f"{NAME} (v{version})", doi)
    head, _, tail = text.partition("\nlicense:")
    return f"{head}\n{entries}license:{tail}" if entries else text


def update_readme(text: str, concept: str) -> str:
    """The README with the concept DOI's badge and the BibTeX entry's DOI filled in at their markers."""
    url = f"https://doi.org/{concept}"
    badge = f"[![DOI](https://img.shields.io/badge/DOI-{concept.replace('/', '%2F')}-007ec6.svg)]({url})"
    if badge not in text:
        text = re.sub(rf"^({re.escape(BADGE_MARK)}.*\n)", rf"\1\n{badge}\n", text, count=1, flags=re.M)
    if f"doi       = {{{concept}}}" not in text:
        entry = re.compile(rf"^({re.escape(BIBTEX_MARK)}.*\n```bibtex\n(?:(?!```).*\n)*?)    url       = \{{[^}}]*\}}",
                           flags=re.M)
        text = entry.sub(lambda m: f"{m.group(1)}    doi       = {{{concept}}},\n    url       = {{{url}}}", text,
                         count=1)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", help="the new release's Zenodo record (id, DOI or URL); the first release needs it")
    parser.add_argument("--version", help="the released version (default: venngram.__about__.__version__)")
    parser.add_argument("--wait", type=int, default=300, help="seconds to wait for Zenodo to list the version")
    parser.add_argument("--dry-run", action="store_true", help="print the updated files instead of writing them")
    args = parser.parse_args(argv)
    version = args.version or runpy.run_path(str(ROOT / "src/venngram/__about__.py"))["__version__"]
    citation_path, readme_path = ROOT / "CITATION.cff", ROOT / "README.md"
    citation = citation_path.read_text(encoding="utf-8")
    concept = concept_of(citation)
    if args.record is None and concept is None:
        parser.error("CITATION.cff records no concept DOI yet: pass the first release's --record")
    deadline = time.monotonic() + args.wait
    while True:
        record = fetch_record(args.record) if args.record else fetch_latest(str(concept))
        if record is not None and released(record)[0] == version:
            break
        if time.monotonic() > deadline:
            listed = released(record)[0] if record is not None else "nothing"
            raise SystemExit(f"Zenodo lists {listed} as the latest version, not {version}; rerun once it is archived")
        time.sleep(15)
    _, date, doi, concept = released(record)
    new_citation = update_citation(citation, version, date, doi, concept)
    new_readme = update_readme(readme_path.read_text(encoding="utf-8"), concept)
    if args.dry_run:
        sys.stdout.write(new_citation)
        return 0
    citation_path.write_text(new_citation, encoding="utf-8")
    readme_path.write_text(new_readme, encoding="utf-8")
    print(f"recorded venngram {version}: {doi} (all versions: {concept})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
