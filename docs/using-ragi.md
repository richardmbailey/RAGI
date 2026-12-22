# Using RAGI

[First question](../README.md#try-a-question) · [Answering architecture](architecture.md) · [Installation and backups](installation.md) · [Publication catalogue](../publications/README.md)

Choose a Topic containing the papers you want to draw on. Ask Chat a research question, then follow the numbered references to see how the evidence supports the answer. Chat uses the permitted text of one Topic at a time. Check important claims against the original PDFs.

## Ask about a prepared Topic

In **Topics**, tick one of the [prepared Topics](../examples/README.md). Open **Documents → Documents in selected topics** to check the papers. **Wiki → Selected topics** shows the saved graph. If no Topic is open for editing, the Wiki starts in this view. The example entries point to selected passages from the original papers. They are a starting point for inspection. They do not represent an independent review of a whole paper or determine the answer to a new question.

In **Topics**, choose **Ask selected topics**. Type your question in Chat and click **Ask RAGI**. Your question, the titles and original text selected for it, and any applied guidance go to the [selected reasoning model](installation.md#choose-a-reasoning-model). Writing, checking and correcting the answer can send this material several times.

### Check a worked example

Select **Energy supply and infrastructure** and ask the question below. It tests whether the answer distinguishes the amount of methane leaving a study area from the emissions produced within it.

> How did Zavala-Araiza and colleagues use aircraft measurements to estimate offshore methane emissions from Mexico’s oil and gas production? Give the central estimate and its 95% confidence interval, and explain how the upwind and downwind fluxes contributed. Distinguish this result from the onshore estimate.

Expand the search summary under the answer. For example, **Searched 5 documents · Selected text from 2 · Cited 1** means the search covered five papers, the writer received text from two, and the answer cites one. Open the references to see which paper supports each estimate. The selection can vary.

- Check [the offshore method on PDF page 4](../publications/papers/energy/a025-a-tale-of-two-regions-methane-emissions-from-oil-and-gas-production-in-offshore-onshore-mexico.pdf#page=4) and [the result on page 5](../publications/papers/energy/a025-a-tale-of-two-regions-methane-emissions-from-oil-and-gas-production-in-offshore-onshore-mexico.pdf#page=5). The authors subtracted an upwind flux of 930 from a downwind flux of 3,700 kg of methane per hour. They report a rounded net rate of **2,800 kg per hour** with a 95% confidence interval of 1,700–3,900.
- Compare [the onshore calculation on pages 7–8](../publications/papers/energy/a025-a-tale-of-two-regions-methane-emissions-from-oil-and-gas-production-in-offshore-onshore-mexico.pdf#page=7). The authors estimated 37,000 kg per hour from all sources in the onshore study area. After allowing for other sources, they attributed **29,000 kg per hour** to oil and gas production and processing. The 95% confidence interval was 19,000–39,000.
- Check the geographical and time limits. These are rates for the study regions during the February 2018 campaign. The cited results alone cannot establish a national annual total.

The [edition notes](../publications/README.md#changes-to-figures-and-cover-material) identify a satellite image omitted from this copy on page 6. The methods and results above are in the scientific text.

## Explore several Topics in the Wiki

1. Tick the Topics in **Topics**. Open **Wiki → Selected topics**. Each Topic groups its own entries, questions, claims and source passages. You can inspect the same paper in two Topics without confusing their saved versions.
2. Use **Find a node** to search by wording, type or Topic. Choose an item under **Graph nodes** to focus on it. Follow the links in the details to inspect the related claim and source location. Use **Fit graph** to see the selection again.
3. Try **Rings**, **Clouds** or **Semantic constellations**. A position in the display does not establish that two studies agree. Check the passages and study designs yourself.

The view accepts up to 100 Topics. Larger graphs have **Next page** and **Previous page** controls. Each page can contain up to 10,000 nodes and 30,000 links. Search applies to the displayed page. Some nodes can appear on more than one page to keep their links readable. The overview can also show up to 20 recent eligible reviewed answers if the library has them.

The prepared Wiki links excerpts from 88 of the 91 PDFs. Use it to locate a passage, check a qualification or decide what to ask. Full-text Chat works from the authorised texts of one Topic, including papers without Wiki entries. It neither uses the Wiki to select evidence nor adds new Chat answers to it.

## Prepare the reading

Use these steps for additional papers or a different selection. Before your first import, open **Status & Settings → PDF tools** and choose **Test with sample PDFs**.

1. In **Topics**, use the empty working area or choose **New topic**. To change an existing collection, choose **Modify topic**. Only one working copy is active at a time.
2. In **Documents**, add the files. Use the processing queue to check each one. If an item is set aside, review the reason. A scanned page may require OCR. A password-protected paper needs an authorised readable copy.
3. Save the working copy in **Topics**. Give a new Topic a title and choose **Save as topic**. Use **Save** for later changes. If search preparation is running, wait for it to finish. Check that the saved version has the expected number of papers.
4. Tick one Topic and choose **Ask selected topics**. Check the version shown in **Chat**. If you want the changes in the current working copy, save them or select **Include my edits** when available.

When processing a PDF, RAGI compares the text from individual word positions with a second reading that preserves the layout. A subscript can introduce a space in one reading, for example between a variable and its subscript. For new imports RAGI can check the position of the smaller letters against the surrounding prose. The complete line must then match a single line or column in the layout reading. This additional check preserves the original wording, page and line positions.

The two readings can share a font error. Check the original page if a sign, exponent or fraction affects the conclusion. Some passages may still require review. Each saved Topic retains the text accepted at preparation.

### Building a large Topic

Add papers in groups and save after each group. Wait for the search indexes to be ready before testing a question. The progress diagram shows **Open Topic** while RAGI checks the selected version and opens the indexes. On a large collection this can take longer than the search itself.

You can ask questions about a prepared example immediately. If you add files, RAGI may have to index passages from earlier papers as well as the new ones. Check the passage count in **Topics** to see how much work remains. Keep the Mac awake while preparation runs.

The number of papers you can store depends on the documents and your Mac. One long, complex PDF may produce more files than many short articles. RAGI limits the file list for a saved version to 256 MiB. The limit applies to the inventory of files, independently of the size of the PDFs or the amount of text the writer can read. Later versions can record changes to an earlier inventory. If the list is too large, RAGI leaves your working Topic open. Keep the original PDFs safe and try a smaller batch. Large collections also require sufficient memory and disk space for the search indexes.

For each newly imported paper, RAGI normally stores the parser observations together. This reduces the number of files in a saved Topic. It keeps individual files if it cannot reproduce them exactly from the combined file, or if the combined file would exceed 128 MiB or 100,000 records. Always back up the entire library.

The 91 example PDFs produced 179,891 parser observations, 177,664 source passages and 49,125 indexed paragraphs. RAGI searches the paragraphs and traces them back to the original passages. The inventories of the 11 saved Topics list 5,520 files, excluding separate search indexes. The file inventories take about 1.9 MB. These figures describe the example documents. The practical size of another collection depends on its contents and on the available storage and memory.

### Topic guidance

Choose **Guidance** on a Topic card. Write a preference, tick **Apply to questions about this Topic** and choose **Save guidance**. For example, ask RAGI to distinguish measured values from fitted estimates and to explain what makes two studies comparable.

Chat shows the active guidance. Choose **Disable for this question** to omit it once. The question takes priority. The writer and editor can use your guidance. The scientific reviewer sees the proposed answer, references and evidence without receiving the guidance itself. Guidance cannot supply evidence or extend permission to read a source.

After scientific approval, RAGI can check coverage and consider [one extra paragraph](architecture.md#s7). It keeps the original if it cannot verify an improvement and the approval remains valid. Open **Topic guidance** under the answer to see the recorded assessment.

### Additional scientific review

In **Status & Settings**, **Additional scientific review** is on by default. RAGI saves the choice for new questions in the current library. You can change it while a question is running. The current answer keeps the setting it started with.

After the writer prepares a draft with references, RAGI can use one extra model call to identify parts of your question that deserve attention. The **Prepare questions** step appears in the activity diagram when this happens. This call receives your question alone. Only the first reviewer receives the suggestions. They may help identify a missing qualification or an overlooked comparison. Further checks and corrections can take time.

RAGI gives the ordinary scientific review priority when time or space is limited. With the switch off, the writer and reviewer can still ask for missing evidence. Both settings retain the same checks on scientific claims, numbers and references. Topic guidance is independent of this switch.

## Ask a self-contained question

Include the outcome, population, comparison and time interval if they matter. Earlier answers remain available in **Saved chats**. A new reading does not take earlier messages as source material.

For the [energy papers](../publications/README.md#try-a-question), try “How do the studies of electricity supply in Japan and China treat the role and cost of energy storage? Why would it be misleading to compare the reported savings directly?” A useful comparison identifies the design of each study and which conclusions depend on its assumptions.

### How RAGI finds the evidence

RAGI checks the document permissions and the version of your selected Topic. It uses the complete permitted extracted text when it fits in a single reading. For a larger Topic, the following steps are automatic.

1. The local embedding model searches the indexed paragraphs for similar meaning. A keyword search looks for the terms you used, including names and technical vocabulary. RAGI searches your complete question and can also search up to three distinct parts of at least three words each. It identifies these parts at line breaks or after a question mark followed by whitespace. It uses the words you supplied.
2. RAGI considers the first 12 passages in each ranking for the full question and the first five for each separate question. It also checks positions 13 to 20 for papers missing from the leading results. It gives priority to papers found by both searches. If the leading results cover fewer than three papers, it also considers up to two further papers found by a single search.
3. RAGI follows these matches back to the original passages. It tries to include each match before using the remaining space for surrounding pages and complete papers. For questions with several parts it gives priority to the opening and adjacent pages of studies that rank highly for the full question. The passages retain their original order and locations. Breaks in line numbers indicate omissions.
4. If RAGI has only part of a paper and there is room for more text, a reader checks for missing evidence before drafting. It can request up to three specific searches. For example, a reported carbon saving might require the area, the time period and the comparison used to estimate it.
5. The writer and the scientific reviewer can request up to two further checks between them. Each can lead to a local search within one paper or across the permitted Topic. Where the relevant text is already present, or no additional material fits, RAGI can reread the existing passages. This focused rereading is also available when the whole Topic fits.

### What a follow-up search changes

RAGI searches the local indexes again using a question about the missing detail. When several searches concern one paper, agreement between them helps identify a useful first passage. If the opening page was missing, RAGI also looks for a relevant passage there. It considers neighbouring lines, including adjacent matches across a page break. This can recover a qualification separated from a result.

Every additional passage must come from the authorised version of the Topic. RAGI checks its original text, location and permissions. The earlier reading retains all its source lines and document labels. A new match can still be unrelated to the question. Once new material enters the reading, the reviewer must check the proposed answer against the expanded evidence before it can reach you.

RAGI can show the full title once per paper to make room for more evidence. Each later passage still identifies the paper by its letter and gives the page number. Before drafting, RAGI can use up to half the space saved on titles for one additional paragraph per request. It first tries to complete a paragraph found by both search methods. When two requests about the same paper find a passage that ranks first in one search, it can also include that passage if it fits. The remaining space is available for later checks.

A search within a paper can return a short caption and a summary while missing the detailed result. If a search has added no substantial match beyond the opening, RAGI can use that same allowance to include the first paragraph under a heading. Both search methods must have found the paragraph. The heading must match a line of the original text immediately above it on the same page. Some headings and paragraph boundaries are missing from the index, so this cannot guarantee that the writer sees every relevant result.

During writing and review, RAGI gives priority to the passages that match the follow-up question. If a match crosses a page break, a running title or caption can separate a result from its qualification. RAGI can use spare space to include the beginning of the next page through a paragraph boundary or to complete a partially selected paragraph found by either search method. It can add up to 1,500 characters of this context per round.

On the second check by the writer or reviewer, a search within one paper can find a passage that RAGI already has. If the lines after that match reach only the start of the next page, RAGI can look again for the rest of the passage. It does so only after finding new material for that request and only within the same space allowance. The original words, page numbers and gaps remain visible to the model. Nearby passages can discuss different results.

A search can miss a relevant paper or a qualification within it. A statement that the evidence is insufficient describes what the reading established. It cannot establish absence from the entire Topic or from the literature.

### How a question becomes an answer

Follow the numbered stages in the [architecture guide](architecture.md) or open [the interactive diagram](architecture.html) from the extracted folder. The central route goes through stages 1, 2, 4, 5 and 8. The other stages depend on the evidence, the draft and your guidance.

```mermaid
flowchart TD
    Q(["Research question"])
    S1["1. Question and Topic"]
    S2["2. Selection of evidence"]
    S3["3. Checks for missing evidence"]
    S4["4. Draft and references"]
    S5["5. Scientific review"]
    S6["6. Corrections"]
    S7["7. Review of Topic guidance"]
    S8["8. Delivery in Chat"]
    D(["Complete or partial answer in Chat"])
    Q -->|Submit| S1
    S1 -->|Topic verified| S2
    S2 -->|Reading ready| S4
    S2 -->|Check for gaps| S3
    S3 -->|Draft or check| S4
    S4 -->|Writer asks| S3
    S4 -->|References ready| S5
    S4 -->|Format or links| S6
    S5 -->|Reviewer asks| S3
    S3 -->|Resume review| S5
    S5 -->|Correction needed| S6
    S6 -->|Recheck changes| S4
    S6 -->|Request wider edit| S5
    S5 -->|Approved without guidance| S8
    S5 -->|Approved with guidance| S7
    S7 -->|Approved version| S8
    S8 -->|Message verified| D
    D -->|New question| S1
```

_If RAGI cannot continue at any stage, Chat displays a message in place of an answer._

The **Evidence Explorer** shows the steps in the order they ran. A step can appear more than once. After delivery, open **How RAGI built this answer**. If Chat withheld the draft, look for **How RAGI handled this question**.

| Activity in Chat | What happened |
| --- | --- |
| **Open Topic** and **Read texts** | RAGI checks the selected version, indexes, permissions and original text. |
| **Semantic search**, **Keyword search** and **Select texts** | A selection is necessary. The first two steps can recur during a follow-up. |
| **Check gaps** and **Follow-up** | Before drafting, RAGI can ask which missing details matter. A follow-up checks what a local search can add, including later requests from the writer or reviewer. |
| **Reread texts** | The model looks for the requested detail in the text already available. |
| **Draft**, **Fix references** and **Revise** | The writer proposes an answer. The application can repair references and request limited changes. |
| **Prepare questions** and **Review** | Only the first review can receive extra questions. Review checks the actual answer against the evidence. |
| **Guidance** | After approval, RAGI can check which preferences the answer addresses. |
| **Final checks** | RAGI verifies the message and its references before showing the answer. |

When RAGI used a selection, expand **Searched … documents** below the answer. It shows how many papers the indexes covered, which pages reached the model and which papers were cited. Under **Follow-up searches**, each entry identifies who requested the search, where it ran and how many new lines it added. A round can contain several searches. Zero new lines can mean the material was already present or that no intact addition fitted. “Selected passages” can mean part of a page. “All extracted text” can still exclude material the PDF reader could not recover. The reasoning model has no general web search in this workflow.

RAGI asks the writer to give the main finding first and draw the evidence together at the end of a longer response. The instructions ask it to check the direction of a change, the comparison group, the time period and any important uncertainty. A fresh model context reviews the proposed answer and each paragraph’s own references. A correct statement elsewhere cannot supply a missing citation.

The reviewer identifies which sentences need a scientific correction. The editor can read the whole draft and its evidence. RAGI inserts the proposed sentences into the original answer and checks that the other text and supporting locations remain intact. A reference can be corrected without changing the wording. An optional suggestion alone cannot authorise a change.

Sometimes a correction requires more than one sentence. For example, changing the time period in a result can change the interpretation in the conclusion. The reviewer can select both sentences, or authorise a larger change with a reason. The editor can make up to two distinct requests for a wider correction on the same draft. RAGI then asks the reviewer to reconsider the unchanged answer. Every revised answer goes through the display, reference and scientific checks again.

If a calculation repeatedly fails verification, RAGI can ask the reviewer which sentences depend on it. The editor can restate what the paper reports, give the supported values and explain any remaining limitation. An unverified derivation cannot be retained just because another paragraph has changed.

Two paragraphs may cite the same page while referring to different lines. For some repeated measurements RAGI also checks whether each paragraph links to the value it reports or provides a verified calculation. The reviewer still has to establish what the value means and whether it applies to the claim.

The writer and reviewer use the same reasoning model and can make the same mistake. Check the original pages when a distinction matters for your research.

### Limits and continuation

| Limit | What you can do |
| --- | --- |
| One Topic per question | Combine papers in the same Topic if a comparison spans subjects. |
| Up to 26 documents and 180,000 source characters per reading, including titles | Larger Topics trigger local search automatically. A more specific question can bring different evidence into the reading. |
| 300,000 UTF-8 bytes per model prompt | Allow room for instructions, citations and review text. A question can exceed this limit even when the papers fit. |
| 100 distinct supporting lines per paragraph and 600 in total | A single numbered reference can cover several lines from one page. RAGI can ask for more precise links if a citation is too broad. |
| Up to 16 initial model calls | The gap check and preparation of review questions each use one call when they run. Chat can ask you to continue earlier if the next call could exceed the token allowance. |
| 60 minutes by default | Check the time setting for your question. When a time extension is offered, choose how much to add or stop. |

These automatic searches are part of the current question. After a partial answer you can ask a separate question about the unresolved point.

Reading a long paper repeatedly can consume the allowance for the question before all 16 calls have been made. A token represents part of the text the service receives or generates. In the standard configuration, Chat can ask for permission when fewer than 100,000 input tokens or 6,000 output tokens remain. Choose **Continue answer** to allow up to four more calls, 400,000 more input tokens and 24,000 more output tokens for this question. You can also choose **Stop**. The time limit stays the same. A separate prompt for **Additional minutes** extends the search or reasoning time.

Continuation resumes the current work. It cannot override document permissions, the size limit on each request or the requirement to check the answer. Actual usage can exceed the estimate. If the model reaches a hard processing limit, RAGI stops without automatically starting the question again. A withheld answer does not show that the information is absent from the papers.

## Inspect the result

Open **Technical details** to see the additional review setting saved with the question. Open **How RAGI built this answer** to check which steps actually ran.

- Open a numbered citation or **References**. Locate the paper and page. Read far enough on both sides to find definitions, time intervals, sample sizes and conditions.
- Check whether a number is measured, assumed, estimated or calculated. Arithmetic can be correct while the comparison is inappropriate.
- Look at the original page for multi-column text, mathematical notation and table headings. If a conclusion depends on a plotted value that is absent from the text, inspect the figure yourself.
- A useful partial answer can identify what remains unresolved. Decide whether a further question would change your interpretation. You can retain the answer without pursuing it. A new question starts a fresh reading.
- Open **Saved chats** to inspect earlier questions and references. If the source version has changed, check the original version before treating an older answer as current. Deleting a chat removes it from the visible history. The library retains local audit records and citations.

See [known limitations](../next_issues_to_resolve.md) for examples of scientific errors to look for.
