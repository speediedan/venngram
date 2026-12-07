# Releasing venngram

A release is a published GitHub release whose tag is `v` plus the package version. Publishing it starts two things at
once:

- the PyPI workflow (`.github/workflows/release-pypi.yml`, on `release: published`) builds the distributions, checks
  the tag against `venngram.__about__.__version__`, attaches the distributions to the release, publishes to TestPyPI,
  and then, once a maintainer approves the `pypi` environment, to PyPI;
- Zenodo's GitHub integration (a repository webhook on `release` events) archives the tag's source and mints a
  version DOI. The first release also mints the concept DOI, which always resolves to the latest version. Zenodo takes
  the record's metadata from `CITATION.cff` at the tag.

Zenodo archives the release whether or not the PyPI workflow succeeds. So everything a release depends on is checked
before it is published.

## One-time setup

Publishing uses trusted publishers (OIDC), so there are no API tokens. Each index needs one registered by an account
owner, and a *pending* publisher can be registered before the project exists there:

| field | [TestPyPI](https://test.pypi.org/manage/account/publishing/) | [PyPI](https://pypi.org/manage/account/publishing/) |
| --- | --- | --- |
| project name | `venngram` | `venngram` |
| owner and repository | `speediedan/venngram` | `speediedan/venngram` |
| workflow | `release-pypi.yml` | `release-pypi.yml` |
| environment | `testpypi` | `pypi` |

The `pypi` GitHub environment requires a maintainer's approval and admits only `v*` tags. A pending publisher does not
reserve the project's name.

## Release candidates

A candidate is never a GitHub release: the workflow would publish it to PyPI, and Zenodo would archive it and give it a
DOI. Publish one to TestPyPI alone:

1. From `main`, create a branch `rc/<version>` (`rc/0.1.0rc7`) that changes only `src/venngram/__about__.py`. Keep the
   branch: it is the candidate's source.
1. Run the workflow by hand. Its PyPI job is skipped:

   ```bash
   gh workflow run release-pypi.yml --ref rc/<version> -f publish_testpypi=true
   ```

1. Run the full CPU suites of the consumers that pin venngram (finetuning-scheduler and interpretune) against the wheel
   from TestPyPI, and their GPU suites with venngram pinned at the commit the candidate was cut from. Record each result
   on the release's tracking issue, with the consumer's commit and what the run did not cover.

An index refuses a reused version, so the next attempt is the next candidate number. A change to a document schema, or
to anything a consumer reads, after a candidate needs a new candidate and new consumer runs.

## Steps

1. Check that the candidate's consumer runs passed, that nothing has landed on `main` since the candidate except the
   version change and documentation, and that documents published on the Hub (the registry, the example
   books) are at the schemas this version reads ([Versions](https://venngram.readthedocs.io/en/latest/versions.html)).
1. Merge a pull request that sets `src/venngram/__about__.py` to the release version (`0.1.0`, never a `.dev0` or
   `rc` version). Its CI must pass, including `tests/test_citation.py`, which keeps `CITATION.cff` valid for Zenodo.
1. Build and check the merge commit from a clean checkout:

   ```bash
   python -m build
   twine check --strict dist/*
   ```

1. The maintainer publishes the GitHub release, or authorizes it for this version by name. Target the merge commit's
   full sha, not `main`, which can move. Publish it as a full release: not a draft, and not a pre-release.

   ```bash
   gh release create v<version> --repo speediedan/venngram --target <full sha> --title "venngram <version>" \
     --notes-file <notes>
   ```

   On the web: *Releases*, *Draft a new release*, create the tag `v<version>` on publish, and pick the merge commit as
   the target.
1. When the TestPyPI job finishes, install that version in a scratch environment and import it. The index pip reads can
   lag the project page by a minute or so: if it has no such version yet, retry rather than treat it as a failure.

   ```bash
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ venngram==<version>
   python -c "import venngram, venngram.tuning; print(venngram.__version__)"
   ```

1. The maintainer approves the `pypi` environment (*Review deployments* on the workflow run). Watch the workflow to its
   end, then install the version from PyPI in a new environment and import it.
1. Check [Read the Docs](https://app.readthedocs.org/projects/venngram/). It creates `stable` at the first release tag
   and moves it at each later one. Check that `stable` built at the tag. Activate the `v<version>` version if it is
   inactive, so that release's docs stay readable.
1. Record the DOIs, from a checkout of `main`, then commit the change in a pull request:

   ```bash
   python scripts/update_citation.py --record <the new Zenodo record's id or DOI>   # the first release
   python scripts/update_citation.py                                                # every later release
   ```

   The first release's record is listed on the repository's page of Zenodo's GitHub integration, and in
   `https://zenodo.org/api/records?q=venngram&sort=mostrecent`. The script waits
   for Zenodo to list the version, then sets `version` and `date-released` in `CITATION.cff` and adds the version
   DOI (and, the first time, the concept DOI) under `identifiers`. The first time, it also adds the README's DOI
   badge and the concept DOI in the "Citing venngram" BibTeX entry. Running it again changes nothing. It reads the
   version from `__about__.py`, so run it before the next step, or pass `--version`.
1. Set `src/venngram/__about__.py` on `main` to the next `.dev0` version.
1. Tell the consumers: each replaces its commit pin with the published version range.

Never delete or re-upload a published version. Fix metadata or documentation with `<version>.post1`, and code with the
next patch release.
