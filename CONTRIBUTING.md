# Contributing to RAGI

Use a fresh checkout and a disposable library. Use invented data or explicitly authorised public papers. Keep credentials, personal information, research notes, private libraries and model outputs out of the repository. See [security reporting](SECURITY.md) if an issue concerns access to data or unsafe input.

## Set up a development environment

Use a Mac with the [application prerequisites](docs/installation.md). These commands install the locked test dependencies and a local Chromium browser for the interface tests.

```bash
uv sync --python 3.13 --locked --extra web --extra dev --extra browser-test
.venv/bin/python -m playwright install chromium
.venv/bin/python scripts/check_release.py
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src
.venv/bin/python -m pytest
```

The standard suite uses temporary libraries. It includes real PDF processing, browser tests and deterministic model responses. It does not establish the quality of answers from a live service. The contained PDF tests depend on compatible macOS tools. The separate Marker check needs a configured installation and `SUPER_RAG_RUN_MARKER_CONNECTED=1`. The exact reference-host comparison needs the matching dependency hashes and `SUPER_RAG_CHECK_REFERENCE_HOST=1`. The default tests still check the approved identities and rejection of altered registries.

To check the answering and publication paths without starting Chromium, run the following from the project root.

```bash
.venv/bin/python -m pytest tests/unit/test_release_files.py \
  tests/unit/test_example_installation.py \
  tests/integration/test_prepared_examples.py \
  tests/unit/test_topic_retrieval.py \
  tests/unit/test_topic_follow_up.py \
  tests/unit/test_review_questions.py \
  tests/unit/test_sentence_corrections.py \
  tests/unit/test_super_rag_quantity_recovery.py \
  tests/unit/test_super_rag_call_continuation.py \
  tests/unit/test_super_rag_ragi_static_accessibility.py \
  tests/unit/test_super_rag_text_reference_repair.py \
  tests/integration/test_super_rag_full_text_chat.py \
  tests/integration/test_super_rag_full_text_guidance.py
```

## Maintain the architecture guide

Edit [the numbered Markdown guide](docs/architecture.md) first. Keep one diagram per stage, name the destinations consistently and label every arrow. In each detail diagram, use `A0`, `A1` and subsequent identifiers for local decisions. Use `S1` to `S8` for links to other stages, `D` for a displayed answer and `H` for a stop. Keep the implementation links under **Instructions and code**.

Run these commands from the application folder.

```bash
.venv/bin/python scripts/render_architecture.py
.venv/bin/python -m pytest tests/unit/test_release_files.py
```

The script copies the overview and its caption into [Using RAGI](docs/using-ragi.md). It updates the [offline guide](docs/architecture.html) and generates the [README diagram](docs/answering-process.svg) from the same drawing. Keep the italic caption directly below the diagram in the Markdown guides and the README. The offline guide retains its hand-positioned SVG overview, styles and browser controls. If a title or route changes, update the SVG to match. Inspect the diagrams on a narrow and a wide screen and in print preview. The tests compare the labels and destinations. They cannot establish that an arrow is easy to follow or that the scientific description is correct.

## What to include in a change

Explain the user-visible problem, what changed and which checks you ran. Add a test that fails before the fix. Preserve document identity and permissions, page locations, exact quotations, numerical checks, cancellation and the final wording presented to the reader. A scientific improvement should be judged against the answer the reader actually sees. Report useful partial answers, omissions and failed attempts separately.

For changes to the publication collection, review the exact edition and any separately credited components. Update the [catalogue](publications/README.md), [credits](publications/credits.csv) and their checks together. The release script checks filenames, file content, catalogue identity, local links and the release number. It cannot grant permission to redistribute a work. Check proposed files and the staged diff before every commit.

### Prepared examples

Keep [the example list](examples/README.md) and its [machine-readable catalogue](examples/topics.json) consistent. Each archive is a fixed, verified Topic with the original PDF bytes omitted. The installer obtains those bytes from the publication folders. Changes to the catalogue or data require a fresh review and an updated digest in the release checker. Use an isolated installation for testing. Never archive a working library or its operational database. A launch with an explicit `--root` opens the requested library without adding the examples.

## Where to look

| Folder | Responsibility |
| --- | --- |
| `src/super_rag/ragi` | Local service, browser interface, saved Topics, job progress and displayed answers |
| `src/super_rag/ingestion`, `corpus` and `library` | PDF preparation, source records, saved versions and citations |
| `src/super_rag/retrieval/direct_scientific_answers` | Evidence reading, writing, verification, correction and delivery decisions |
| `src/super_rag/semantic` and `runtime` | Provider calls, time limits, cancellation and durable execution |
| `tests/unit` and `tests/integration` | Local checks and end-to-end workflows |

The [current issues](next_issues_to_resolve.md) describe specific scientific and engineering problems where a contribution would be useful.
