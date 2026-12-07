---
name: venngram-release
description: Prepare, gate, publish and close out a venngram release - the TestPyPI candidate, the consumers' CPU and GPU runs against it, the maintainer's authorization, the GitHub release, the PyPI approval, and the Zenodo, Read the Docs and consumer follow-up. Use when cutting a release candidate, checking whether a version is ready, or releasing one.
license: Apache-2.0
---

# Releasing venngram

[`RELEASING.md`](../../../RELEASING.md) is the procedure: follow its steps in order. This skill adds what an agent
needs around them: who may do what, the evidence to collect, and the mistakes that cannot be undone.

## Who does what

| action | who |
| --- | --- |
| candidate branch, TestPyPI candidate, consumer runs, version pull request, release notes | the agent, within its own permissions |
| merging the version pull request | the maintainer authorizes it for that pull request |
| the GitHub release (the tag) | the maintainer publishes it, or authorizes the agent to, naming the version |
| approving the `pypi` environment | the maintainer only: never approve it for them, even with their credentials |

An answer that asks for more checks, or grants one of these, does not grant the others. Approval of one version does
not carry over to the next.

## What cannot be undone

- **A published GitHub release** starts the PyPI workflow and makes Zenodo mint a DOI at once, whether or not the
  workflow succeeds. Never publish one for a candidate, a pre-release included.
- **An uploaded version**, on TestPyPI or PyPI: an index refuses a reused filename. Publishing the release uploads
  `<version>` to TestPyPI, so do not upload it there by hand first.
- **A published tag**: never move or delete one.

## Evidence before asking

Put these in the tracking issue and quote them in the request. State what was not covered.

| check | how |
| --- | --- |
| candidate source | the commit it was cut from, and that the wheel differs from it only in the version |
| each consumer, full CPU suite | against the TestPyPI wheel: passed, skipped and failed, with the consumer's commit |
| each consumer, GPU suite | with venngram pinned at the candidate's source commit |
| version pull request | every check green at its head, and a clean build passes `twine check --strict` |
| `main` | `git log <candidate commit>..origin/main` is empty, or lists only documentation |
| `pypi` environment | `gh api repos/speediedan/venngram/environments/pypi`: a required reviewer, and only `v*` tags |
| Zenodo webhook | active, and its last delivery answered 202 (below) |
| release notes | every example run, every name imported and every link fetched at the release commit |

Compare the release wheel with the candidate's before asking: only `venngram/__about__.py` and the `dist-info` metadata
may differ. If anything a consumer reads differs, cut the next candidate and run the consumers again.

**The webhook's URL holds a secret token.** Never print a hook's `config`:

```bash
gh api repos/speediedan/venngram/hooks --jq '.[] | {id, active, events, updated_at, code: .last_response.code}'
```

A release sends Zenodo several events. One delivery answering 409, "The release has already been received", is normal:
check that the record exists rather than redelivering.

## Asking

Ask once, with the evidence, naming the pull request and its head, the tag, the target and the notes file. Say that
publishing makes Zenodo mint a DOI and uploads to TestPyPI, and that approving `pypi` uploads to PyPI. Then wait.

## After PyPI

Finish `RELEASING.md`'s last steps in order: the DOIs before the next `.dev0`, since `scripts/update_citation.py` reads
the version from `__about__.py`. A release is closed out when the version installs from PyPI, `stable` shows it on Read
the Docs, `CITATION.cff` has its DOI, `main` is at the next `.dev0`, and each consumer knows the range to depend on.
