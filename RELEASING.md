# Releasing venngram

A release is a published GitHub release whose tag is `v` plus the package version. Publishing it starts two things at
once:

- the PyPI workflow (`.github/workflows/release-pypi.yml`, on `release: published`) builds the distributions, checks
  the tag against `venngram.__about__.__version__`, attaches the distributions to the release, and publishes to
  TestPyPI and then PyPI;
- Zenodo's GitHub integration (a repository webhook on `release` events) archives the tag's source and mints a
  version DOI. The first release also mints the concept DOI, which always resolves to the latest version. Zenodo takes
  the record's metadata from `CITATION.cff` at the tag.

Zenodo archives the release whether or not the PyPI workflow succeeds, and an archived version cannot be withdrawn.
So everything a release depends on is checked before it is published.

## Steps

1. Merge a pull request that sets `src/venngram/__about__.py` to the release version (`0.1.0`, never a `.dev0` or
   `rc` version). Its CI must pass, including `tests/test_citation.py`, which keeps `CITATION.cff` valid for Zenodo.
1. Create the GitHub release from that merge commit, with tag `v<version>` (`v0.1.0`). Publish it as a full release:
   not a draft, and not a pre-release.
1. Watch the PyPI workflow run to its end, and check the package on PyPI.
1. Record the DOIs, from a checkout of `main`, then commit the change in a pull request:

   ```bash
   python scripts/update_citation.py --record <the new Zenodo record's id or DOI>   # the first release
   python scripts/update_citation.py                                                # every later release
   ```

   The first release's record is listed on the repository's page of Zenodo's GitHub integration. The script waits
   for Zenodo to list the version, then sets `version` and `date-released` in `CITATION.cff` and adds the version
   DOI (and, the first time, the concept DOI) under `identifiers`. The first time, it also adds the README's DOI
   badge and the concept DOI in the "Citing venngram" BibTeX entry. Running it again changes nothing.

## Release candidates

A candidate is never a GitHub release: Zenodo would archive it and give it a DOI. Publish one to TestPyPI alone from
a branch that sets the candidate version:

```bash
gh workflow run release-pypi.yml --ref rc/<version> -f publish_testpypi=true
```
