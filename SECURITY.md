# Reporting a security issue

If a bug could expose private documents, bypass a source restriction or allow an untrusted file to affect the computer, contact the maintainer privately. Use **Security → Report a vulnerability** on GitHub when available. Otherwise ask the maintainer for a private contact channel without posting sensitive details.

Include the RAGI version, macOS version, affected step, expected outcome and what happened. A minimal example using invented text is ideal. Keep personal PDFs, libraries, credentials, full logs, prompts, saved answers and local paths out of public issues. Please wait for a fix before publishing reproduction details.

## Using RAGI safely

- Keep RAGI and any locally hosted models on the local computer. Do not forward their ports.
- Keep library folders, backups and credentials outside the source directory. Close RAGI before copying a library.
- Deleting a saved chat removes it from the visible history. Local audit records and citations remain. Treat the library and any backups as sensitive.
- Use PDFs from sources you trust. A successful import does not establish that a document is safe or scientifically reliable.
- Full-text Chat sends the selected material to the configured reasoning provider. Check your permission to disclose the question, guidance, titles and text. A server on your computer could forward a request to a remote service. Check how it handles your data.
- Verify the provider address before checking a model. The connection check can send a small test request to that address. Enter keys only in **API key**. RAGI keeps the key in memory while it runs. Stop the RAGI server when you are finished. Closing a browser tab leaves the server running. See [model settings and privacy](docs/installation.md#choose-a-reasoning-model).
- Treat the testing fixtures as test data. In particular, the active-content fixture is intended for checks that reject unsafe files. Use the [publication examples](publications/README.md) for normal reading.
