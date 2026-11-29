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
"""Sphinx configuration for venngram's documentation (built on Read the Docs with warnings as errors)."""
import os
import re
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
GENERATED = HERE / "generated"
REPO = "https://github.com/speediedan/venngram"

_spec = spec_from_file_location("venngram_about", SRC / "venngram" / "__about__.py")
_about = module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_about)  # type: ignore[union-attr]

project = "venngram"
author = "Daniel Dale"
copyright = "2025-2026, Daniel Dale"  # noqa: A001
version = release = _about.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

# venngram's heavy dependencies are imported for their types and lazily for their work; the docs build reads only the
# docstrings and signatures, so it mocks them rather than installing torch.
autodoc_mock_imports = ["torch", "transformers", "peft", "huggingface_hub", "pyarrow", "safetensors"]
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_dmath_allow_space = False
myst_dmath_allow_digits = False
myst_heading_anchors = 3

intersphinx_mapping = {"python": ("https://docs.python.org/3", None)}

# The layout finetuning-scheduler's and interpretune's docs share: stock pydata-sphinx-theme at full width
# (_static/main.css), and the whole captioned toctree in the primary sidebar on every page
# (_templates/sidebar-nav-full.html), since every page is a child of ``index``.
html_theme = "pydata_sphinx_theme"
html_title = f"venngram {release}"
# Read the Docs supplies the canonical URL of the version being built; local builds fall back to ``latest``.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "https://venngram.readthedocs.io/en/latest/")
html_theme_options = {
    "github_url": REPO,
    "navbar_center": [],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_nav_level": 1,
    "navigation_depth": 2,
    "collapse_navigation": False,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
    # the compact mark in the header; the landing page shows the full logo, with its operator symbols
    "logo": {"image_light": "_static/logo/venngram-mark-light.svg", "image_dark": "_static/logo/venngram-mark-dark.svg",
             "text": "venngram", "alt_text": "venngram"},
}
html_favicon = "_static/logo/venngram-icon.svg"
html_sidebars = {"**": ["sidebar-nav-full"]}
html_context = {"github_user": "speediedan", "github_repo": "venngram", "github_version": "main",
                "doc_path": "docs/source"}
html_static_path = ["_static"]
html_css_files = ["main.css"]
templates_path = ["_templates"]

# sphinx-copybutton: copy the code, not the ``>>>``/``...`` prompts or doctest output
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
copybutton_only_copy_prompt_lines = True
# the README copy is the index page's content, included there, not a page of its own
exclude_patterns = ["_build", "generated/README.md"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"

#: Modules that hold no API.
NO_API = ("venngram.__about__", "venngram.__main__")


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


#: The README links to these docs by their published URL; on the docs' own landing page those links become links to
#: the pages, so they stay within the version being read.
DOCS_URL = re.compile(r"\]\(https://venngram\.readthedocs\.io/en/latest/([\w-]+)\.html(#[\w-]+)?\)")


#: Where the README's images are published: absolute, since the README is also the package's PyPI page.
RAW_STATIC = "https://raw.githubusercontent.com/speediedan/venngram/main/docs/source/_static/"

#: A README image with a dark variant: ``<picture>``, one dark ``<source>``, then the light ``<img>``.
PICTURE = re.compile(r'<picture>\s*<source media="\(prefers-color-scheme: dark\)" srcset="(?P<dark>[^"]+)">\s*'
                     r'<img alt="(?P<alt>[^"]*)" src="(?P<light>[^"]+)" width="(?P<width>\d+)">\s*</picture>')


def _readme() -> None:
    """The README is the landing page: copied for the index, with links into these docs made links to their pages,
    images pointed at the docs' own copies, and other relative links made absolute."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r"\]\((?!https?://|#)([^)]+)\)", lambda m: f"]({REPO}/blob/main/{m.group(1)})", text)
    # the API reference is the one page written in reStructuredText
    text = DOCS_URL.sub(lambda m: f"]({m.group(1)}.{'rst' if m.group(1) == 'api' else 'md'}{m.group(2) or ''})", text)
    # the README shows its images (the logo, diagrams) by absolute URL, so they also render on PyPI; the docs serve
    # their own copies, and the landing page shows the full logo where the README shows the compact mark
    text = text.replace(RAW_STATIC, "_static/")
    text = text.replace("_static/logo/venngram-mark-", "_static/logo/venngram-logo-")
    # a <picture> follows the reader's system color scheme; the docs follow their own theme switcher instead
    text = PICTURE.sub(lambda m: f'<img class="only-light" alt="{m["alt"]}" src="{m["light"]}" width="{m["width"]}">'
                       f'<img class="only-dark" alt="{m["alt"]}" src="{m["dark"]}" width="{m["width"]}">', text)
    _write_if_changed(GENERATED / "README.md", text)


def _api() -> None:
    """One page per module, from each module's docstring and its public names (``__all__``)."""
    pages = GENERATED / "api"
    pages.mkdir(parents=True, exist_ok=True)
    # walk the files, not the packages: importing a subpackage here would need its mocked dependencies
    found = [".".join(p.relative_to(SRC).with_suffix("").parts) for p in (SRC / "venngram").rglob("*.py")]
    packages = {n.removesuffix(".__init__") for n in found if n.endswith(".__init__")}
    names = sorted(n.removesuffix(".__init__") for n in found if n.removesuffix(".__init__") not in NO_API)
    for name in names:
        # a package re-exports its modules' names; each is documented once, where it is defined
        extra = ("   :no-members:\n\nIts public names are documented in the modules that define them.\n"
                 if name in packages else "")
        _write_if_changed(pages / f"{name}.rst", f"{name}\n{'=' * len(name)}\n\n.. automodule:: {name}\n{extra}")
    toc = "\n".join(f"   generated/api/{n}" for n in names)
    _write_if_changed(HERE / "api.rst", "API reference\n=============\n\nEvery module, with its public names (its "
                      "``__all__``). A name not listed is internal.\n\n.. toctree::\n   :maxdepth: 1\n\n" + toc + "\n")


GENERATED.mkdir(exist_ok=True)
_readme()
_api()
os.environ.setdefault("VENNGRAM_CACHE", str(HERE / "_build" / "cache"))  # an import never touches the user's cache
