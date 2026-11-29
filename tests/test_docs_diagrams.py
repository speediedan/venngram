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
"""The docs diagrams' light and dark copies match their sources, and every copy a page or the README shows exists."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "docs" / "source" / "_static"


def test_diagram_copies_are_current():
    run = subprocess.run([sys.executable, "scripts/render_diagrams.py", "--check"], cwd=ROOT, capture_output=True,
                         text=True)
    assert run.returncode == 0, f"run scripts/render_diagrams.py:\n{run.stdout}"


def test_every_shown_image_exists():
    pages = [ROOT / "README.md", *sorted((ROOT / "docs" / "source").glob("*.md"))]
    shown = set()
    for page in pages:
        text = page.read_text(encoding="utf-8")
        shown |= set(re.findall(r"_static/((?:diagrams|logo)/[\w.-]+\.svg)", text))
    assert shown, "no page shows a diagram or the logo"
    missing = sorted(p for p in shown if not (STATIC / p).is_file())
    assert not missing, f"shown but not in docs/source/_static: {missing}"
