# RAGI

RAGI helps you investigate scientific questions using the papers you choose. Ask what causes an observed pattern, how large an effect is or how much confidence to place in a finding. RAGI draws together the evidence, checks its draft against the cited passages and links the answer to the original PDF pages.

You can build a library from your own PDFs or start with the [11 example Topics and 91 open-access PDFs](examples/README.md) included in **RAGI v0.1 for macOS**. A Topic is a collection of papers you want to draw on for a question. The examples are ready to search as soon as you finish setup.

[Install on a Mac](#install-on-a-mac) · [Try a question](#try-a-question) · [How RAGI answers](#how-ragi-answers) · [User guide](docs/using-ragi.md)

## What you can do

- **Investigate a mechanism** by asking which observations support it, what else could explain them and what evidence would distinguish the alternatives.
- **Check an estimate** by asking how the authors obtained it, which population or time period it describes and how uncertain it is.
- **Trace a claim to its source** by opening a numbered reference. Read the surrounding text and check the original page. You can also see which papers RAGI searched, selected and cited.
- **Set Topic guidance** with a note such as “Distinguish field measurements from model predictions.” You can turn guidance off for any question.
- **Follow the review** in the Evidence Explorer as RAGI looks for missing evidence, checks claims and revises individual sentences.
- **Explore several Topics together** in the Wiki graph. Select a claim or question to see the passages behind it.
- **Build your own collection** by importing PDFs and scans. Save versions of a Topic and revisit answers with their references.
- **Choose a model** for writing and review. Use GPT-6.2 Sol through Codex, an OpenAI-compatible service or a model running on your Mac.

![Four example Topics in RAGI with paper counts, Wiki graphs and guidance controls](docs/prepared-topics.png)

## Install on a Mac

Use a Mac with Apple silicon and an internet connection for setup. The ZIP, application, example library and local search model take about 11 GB altogether. Allow extra space for setup and your own papers.

1. Above the files on GitHub, choose **Code → Download ZIP**.
2. In Finder, double-click the ZIP if it has not opened automatically. Move the entire folder to a permanent location on your Mac.
3. Open the folder and double-click **Start-RAGI.command**. A Terminal window opens. Read the setup list. To accept it, type **y** and press **Return**. Your Mac may ask for an administrator password. Downloads can take several minutes.
4. For the default Chat model, follow the prompt to sign in to Codex with your own account. You can skip sign-in to browse the papers or [choose another model](docs/installation.md#choose-a-reasoning-model).
5. Leave Terminal open. In your browser, go to the address shown in Terminal, usually [http://127.0.0.1:8765](http://127.0.0.1:8765). Look for **11 Topics**.

If macOS blocks the launcher or setup stops, see [installation help](docs/installation.md#help-with-first-launch). To quit, press **Control-C** in Terminal. Double-click the same launcher to return to your library.

## Try a question

In **Topics**, tick **Agriculture, land use, and food systems** and choose **Ask selected topics**. Chat reads one Topic at a time.

**Before you ask**, check which model Chat will use. Your library and search indexes stay on your Mac. The model receives your question, active guidance, titles and selected text, which can include whole papers. Check that you may share this material with the provider.

Paste this question into Chat and click **Ask RAGI**.

> Why can rewetting drained peatlands reduce warming even if methane emissions rise? How does the time of rewetting affect the conclusion?

Open a numbered reference and check the explanation against [the first two pages of the paper by Günther and colleagues](publications/papers/agriculture/a108-guenther-2020-peatland-rewetting.pdf#page=1). In their model, delaying rewetting allows carbon dioxide emissions to continue. Methane released after rewetting has a shorter atmospheric lifetime. Does the answer explain why that difference matters over time?

The authors modelled global scenarios. To explore how far their findings apply to one site, try a second question.

> What would I need to measure at a particular drained peatland to estimate how rewetting it would affect warming over the next 30 years?

## How RAGI answers

RAGI reads the permitted text of the selected Topic in full when it fits. For larger Topics, it searches by meaning and keyword, then reads the original passages in context. The writer and reviewer can request a focused search for a missing detail, such as the period over which a rate was averaged.

[![How a question moves through evidence selection, drafting, scientific review, corrections and delivery in Chat](docs/answering-process.svg)](docs/architecture.md)

_If RAGI cannot continue at any stage, Chat displays a message in place of an answer._

The reviewer checks each paragraph against its citations. RAGI checks the inputs, units and results of calculations the model identifies. It can correct one sentence while keeping the rest of the answer intact, then review the whole answer again. [Additional scientific review](docs/using-ragi.md#additional-scientific-review) is on by default. A partial answer can explain what remains uncertain.

Follow the [numbered stages](docs/architecture.md) or open **docs → architecture.html** in the downloaded folder for the interactive diagram. The [worked methane example](docs/using-ragi.md#check-a-worked-example) shows how to check an estimate against its source.

RAGI can miss evidence or misinterpret a result. Verify important conclusions against the papers. Chat can read captions and discussion of figures. Inspect the figure yourself for values shown only in a graph.

## Guides and licences

- [Using RAGI](docs/using-ragi.md) · [Model choices, privacy and backups](docs/installation.md) · [Known limitations](next_issues_to_resolve.md)
- [Example questions](examples/README.md) · [Publication catalogue](publications/README.md) · [Credits and terms for each paper](publications/credits.csv)
- [Contributing](CONTRIBUTING.md) · [Reporting a security issue](SECURITY.md)

The [Apache License 2.0](LICENSE) covers the software. Each publication retains its own licence. See the [notices](NOTICE) and [edition notes](publications/README.md#changes-to-figures-and-cover-material) for attribution and changes to individual copies.
