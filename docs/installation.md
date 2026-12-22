# Installing and maintaining RAGI

[Overview and first question](../README.md) · [Using RAGI](using-ragi.md) · [Known limitations](../next_issues_to_resolve.md)

Use a Mac with Apple silicon. RAGI relies on macOS tools to read and isolate PDFs. Compatibility with Intel Macs has not been verified.

## First launch

Plan for the download (about 1.6 GB), the extracted application (about 1.7 GB), the example library (about 3.4 GB) and the local search model (about 4.3 GB). You also need space for installation files, additional software and your own papers. Setup needs an internet connection and may ask for an administrator password.

1. On the [main GitHub page](../README.md), choose **Code → Download ZIP** above the file list. If you need help finding it, see [GitHub’s download instructions](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives).
2. In Finder, open **Downloads**. If the file still ends in `.zip`, double-click it. Move the extracted folder to a local folder where you can save files. Keep **examples**, **publications** and the launchers together. Use a location outside cloud storage if the library should stay on this Mac.
3. Double-click **Start-RAGI.command**. Terminal opens and lists the software RAGI needs. Review the list. To approve the steps, type **y** and press **Return**. Pressing **Return** alone declines. Setup may also prompt you to install Apple’s command-line tools.
4. When asked whether to open Codex sign-in, type **y** and press **Return** to use your account. You can skip this step to explore the library or [choose a different model](#choose-a-reasoning-model). Access to the default model depends on your account.
5. Leave Terminal open. RAGI checks the PDFs, copies the prepared library beside the application and verifies the search indexes. Allow several minutes. New downloads can take longer.
6. When Terminal prints the web address, open it in your browser. The usual address is [127.0.0.1 on port 8765](http://127.0.0.1:8765). **Topics** should show [11 prepared collections](../examples/README.md). Try the [first question](../README.md#try-a-question).

Press **Control-C** in Terminal to stop RAGI. To use the same library again, double-click **Start-RAGI.command** in the same folder. You can also start RAGI from that folder in Terminal with `./run.sh`.

## Help with first launch

- **macOS blocks the launcher.** Check where the download came from. If macOS reports damage or malware, stop. If the developer cannot be verified, read [Apple’s guidance on opening downloaded software](https://support.apple.com/en-gb/102445) before deciding whether to proceed. On a managed Mac, contact your administrator.
- **Setup closes or stops.** Reopen the launcher and read the last message. Python 3.13 and the application packages are required. If you declined them, you can approve them when you reopen RAGI. Let the launcher set up a fresh environment in a new folder if an existing one needs repair.
- **The browser cannot connect.** Keep Terminal open, wait for setup to finish and use the exact address it prints. Check for a message about a port already in use before starting another copy.
- **You can see papers but cannot ask a question.** Open **Status & Settings**. [Check the local search model](#check-the-components) and [choose a reasoning model](#choose-a-reasoning-model). The prepared papers already have search indexes. A search by meaning also needs the local model to process your question.
- **A library folder already exists.** Read [Pick the right library](#pick-the-right-library) before making changes. Keep the existing library intact.

## What setup installs

| Component | Purpose |
| --- | --- |
| uv and Python 3.13 | Install the locked application and web dependencies in `.venv`. Development and browser test tools are optional. |
| Poppler and Tesseract | Read text and scanned pages. RAGI checks the available tools and keeps a record for the library. |
| Ollama with `qwen3-embedding:4b-q8_0` | Embed questions for local semantic search and build embeddings for new documents. The model download is about 4.3 GB. |
| Codex CLI | Run the default writer and reviewer with `gpt-6.2-sol` at high reasoning effort. You can also use an OpenAI-compatible API or a downloaded Ollama model. |

## Confirm what is running

To find the software version, open **Status & Settings → Service details** and read **Release**. The separate **Runtime profile** identifies the configuration RAGI uses to read and check evidence. It has its own numbering.

In Terminal, check **Application folder**, **Library** and **Chat**. The standard Chat setting reads one Topic and checks the answer independently. Confirm your model in **Status & Settings → Reasoning model**.

Both launchers use the same code and library rules. Stop a running session before starting another. The launcher can restart a server from the same application folder on the same port. If a different application owns that port, choose a free port or stop the other service first.

Keep the web server on the local computer. RAGI is a personal research application. Do not expose the port through a public tunnel or shared network service.

RAGI uses Python 3.13 to monitor the isolated processes that read PDFs on macOS. Before importing your papers, open **Status & Settings → PDF tools** and choose **Test with sample PDFs**. Confirm that all four checks pass. Marker uses its own separate environment.

## Pick the right library

Check **Application folder** and **Library** in Terminal before adding papers. The normal launcher puts the examples in a sibling directory with `-example-library` after the application folder’s name. A folder called `RAGI` therefore has a sibling called `RAGI-example-library`. This becomes your working library. Back it up if you want to keep the changes you make there.

The default launch uses this library even if the shell or a local settings file names a different library. It verifies a receipt on subsequent launches and preserves your changes. If a folder already occupies that location without a matching receipt, RAGI stops. Choose a fresh application folder. Do not delete a library to solve a startup problem.

To open another library, use `--root` with the full path to that library. To start with a clean workspace, choose an unused path outside the application. For example, run the following command from the application folder.

```bash
./run.sh --root "$HOME/RAGI-personal-library" --port 8766
```

Open [127.0.0.1 on port 8766](http://127.0.0.1:8766). This explicit launch skips the examples. Leave `RAGI_SAVED_BODY_ROOT` unset unless you intentionally keep saved Topics separately. Use the same library path each time. In a new, empty library, open **Status & Settings → Editing workspace** and choose **Initialize clean body** if prompted. If you expected existing Topics, stop and check the path first.

Keep separate installations from using the same library at the same time. If a new download reports a changed file, keep any existing library safe and extract the complete archive into a new location. Do not mix data files from different distributions.

## Check the components

- **PDF tools** offers **Text and scan reader** for ordinary use. Choose **Test with sample PDFs**. The four tests cover text, a scan, a rotated two-page file and detection of an encrypted PDF. A passing test establishes basic compatibility. Tables, columns and equations can still be misread. If the setting is available, **Use RAGI’s tested versions** requires the matching tools to remain installed. Marker needs its own compatible local installation.
- **Ollama** must be running for local embeddings. If necessary, open the Ollama application or run `ollama serve`. A missing model can be downloaded with `ollama pull qwen3-embedding:4b-q8_0`. If an update changes compatibility, open **Recovery and diagnostics**, check **Ollama release compatibility** and use **Accept verified release** only after a successful check. If the model identity or vectors differ, investigate the reported mismatch.
- **Reasoning model** shows the saved choice for this library. Check the active model and the destination shown in Chat before asking. If the selected model cannot run a request, RAGI reports the problem without changing provider.
- **Documents** lists the papers in selected Topics and shows the processing queue for the working copy. If a file needs attention, check its recorded reason before retrying. Use a readable, authorised copy of the same paper for a replacement. Wait for document and search preparation to finish before saving.

## Choose a reasoning model

Open **Status & Settings → Reasoning model**. This choice affects writing, scientific review and corrections. Document preparation, search and embeddings still run locally. The model may receive your question, guidance, titles and full papers several times. Check your permission to share the material and the provider’s charges and data policy.

- **Codex** is the default. If signed out, run `codex login` in Terminal and choose **Recheck sign-in** in Chat or Settings. The sign-in check leaves your question in the editor and sends no question. Codex checks model access when you ask.
- **OpenAI-compatible API — hosted or local** requires a model name and an **API base URL**. Include the API path, for example `https://api.openai.com/v1`. RAGI appends `/chat/completions`. Hosted services require HTTPS and an **API key**. Enter it in the password field. RAGI sends it as a bearer token to that address. Never put credentials in a URL.
- For the same API on your Mac, choose **Use localhost** and edit the port and path to match your server, for example `http://127.0.0.1:1234/v1` or `http://localhost:11434/v1`. Leave **API key** blank if the local server accepts requests without one. Check whether that server runs inference locally or forwards requests elsewhere.
- For the native **Ollama** interface, enter the local server address, for example `http://localhost:11434`, without `/v1`. Choose **Refresh installed models**, select a downloaded reasoning model and set the context capacity to suit the model and available memory.

For a compatible API or Ollama, start with **Request structured output**. If the server cannot enforce the requested format, choose **JSON instructed in prompt**. RAGI validates responses in either mode. Choose **Check model**. This sends a small test request with any supplied key and may incur a charge. Check the address and reported model before choosing **Apply model**. Apply the checked choice within ten minutes. The test uses a short prompt without your documents. RAGI checks the model name returned by a compatible API on later requests. A server can use an alias, so that name alone cannot establish which model served the request.

RAGI saves your choice for this library. It keeps any API key in memory only. After restarting RAGI, re-enter the key and check and apply the model again. Closing the browser tab alone leaves RAGI running.

A successful check establishes that the server can handle a small request. Scientific questions can require much more context and reliable structured answers. A small model may reach its output limit, fail review or leave you without a usable answer. Try a stronger model before drawing conclusions about the papers.

## Optional local reranking

Under **Status & Settings → Passage ranking**, choose **Use local reranker**. It starts off. If setup is needed, **Install and enable** downloads the Qwen3-Reranker-4B weights (about 8 GB) and local runtime. RAGI verifies the files and starts the service. Leave the app open during setup. Logs are under `models/qwen3-reranker-4b/` in the library. Switch it off in the same place. This setting applies to the separate ranked passage search. Full-text Chat uses the keyword and embedding indexes directly for large Topics and requires no reranker.

## Find the diagrams

Open [`architecture.html`](architecture.html) in the `docs` folder with a browser. The guide works offline, including the links between stages and the explanations under **Instructions and code**. The [Markdown version](architecture.md) links directly to the implementation files.

## Back up, move or update

Stop RAGI and copy the **entire library directory** to a private backup location. If you configured separate storage for saved Topics, copy that too. A database copy by itself omits source files and other state. Keep the backup outside Git.

To check a backup, restore a copy into a different, empty directory. Start with `--root` pointing to that copy, check the library path, then inspect the Topics, a saved chat and its references. Keep the original until you have verified the restored copy.

Copying an installed library can change the file identities RAGI uses to verify search indexes. After a restore, you can still inspect saved answers and their references. If a Topic shows **Prepare saved search**, click it and wait for preparation to finish before asking a new question. This rebuilds the search indexes for that saved version. You do not need to import the PDFs again. A fresh installation verifies and registers the supplied indexes automatically.

To update, back up your library first. Extract the complete download into a new folder and let setup install the software there. A normal launch creates a separate example library beside that folder. To work with your existing library, [specify its location](#pick-the-right-library) when you start RAGI. Keep the backup until you have checked your Topics, chats and references.

[Return to the first question](../README.md#try-a-question) · [Report a problem safely](../SECURITY.md)
