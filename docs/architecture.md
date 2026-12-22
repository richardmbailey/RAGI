# How RAGI prepares and checks scientific answers

RAGI v0.1 · Full-text Chat · One selected Topic

[Open the illustrated guide](architecture.html) · [Using RAGI](using-ragi.md) · [How failures are handled](#limits)

<a id="s0"></a>

## 0. From question to answer

Chat answers from the permitted text of one Topic. It reads all that text when it fits. For a larger collection, RAGI searches locally and gives the writer a selection. The reviewer checks the proposed answer against that reading and the passages cited for each paragraph.

The shortest route goes through stages 1, 2, 4, 5 and 8. Stage 3 investigates missing evidence. Stage 6 corrects a draft. Stage 7 checks how the answer addresses any Topic guidance. A draft that cannot be verified stays out of Chat.

[1. Question and Topic](#s1) · [2. Selection of evidence](#s2) · [3. Checks for missing evidence](#s3) · [4. Draft and references](#s4) · [5. Scientific review](#s5) · [6. Corrections](#s6) · [7. Review of Topic guidance](#s7) · [8. Delivery in Chat](#s8)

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

### What the progress diagram shows

The **Evidence Explorer** shows each step as it happens. **Review** can appear again after **Revise**. A completed step means that the operation finished. Only the final checks establish that Chat can display the answer.

### An example from Energy supply and infrastructure

To check an answer about methane emissions in Mexico, open PDF pages 4, 5, 7 and 8 of the aircraft study (a025). Distinguish the net offshore estimate of 2,800 kg of methane per hour, after allowing for upwind flux, from the onshore oil and gas estimate of 29,000 kg per hour.

<a id="s1"></a>

## 1. Question and Topic

When you ask a question, RAGI records which version of the Topic to read and which settings apply. The selected reasoning model may receive the question, source text and active guidance several times.

```mermaid
flowchart TD
    subgraph here["1. Question and Topic"]
        A0["Check the question and Topic"]
        A1["Record the version, guidance and review setting"]
        A2["Check access, indexes and model"]
    end
    H(["No answer is displayed"])
    S2["2. Selection of evidence"]
    A0 -->|One Topic| A1
    A0 -->|Invalid selection| H
    A1 -->|Settings recorded| A2
    A2 -->|Topic verified| S2
    A2 -->|Cannot open| H
```

### Which documents are available

Use one saved Topic or its eligible working copy. Save changes or select **Include my edits** when offered. The document version, access rules, guidance revision and **Additional scientific review** setting apply to this question. Ask a self-contained question. Saved chats remain available to you, but the writer starts a fresh reading.

### What RAGI prepares locally

When preparing a Topic, RAGI records the extracted text and its locations. It builds keyword and semantic indexes of paragraphs. The prepared examples already contain these indexes. At **Open Topic**, RAGI checks the selected version and its indexes. An unavailable index can prevent a question even if the papers are short.

The reading can include captions, text about figures and recoverable table text. Chat cannot infer values from the image of a graph. A reading of the whole extracted text can still omit material that the PDF reader missed. The Wiki lets you inspect saved links across Topics. Chat selects evidence directly from the permitted documents and saves the result in Chat.

### Which model does the work

The default is GPT-6.2 Sol through Codex CLI at high reasoning effort. You can choose a checked OpenAI-compatible service or a local Ollama model in **Status & Settings**. The same choice applies to writing, review and correction. Each task has its own instructions and inputs. The application disables Codex tools and offers no web search to the model. Check how any server you choose handles the supplied material.

### Instructions and code

By default, cli.py enables full-text Chat for the standard launcher. The runtime records the question settings and saved_project_search.py calls primary_text.answer. In transport.py, ROLES defines seven tasks. The separate plan function requests questions for the first review in stage 5. The boundary checks in science.py separate the instructions, question, preferences, working material and original text.

**Code** · [run.sh](../run.sh) · [cli.py](../src/super_rag/ragi/cli.py) · [runtime.py](../src/super_rag/ragi/runtime.py) · [chat_sources.py](../src/super_rag/ragi/chat_sources.py) · [chat_switches.py](../src/super_rag/ragi/chat_switches.py) · [saved_project_search.py](../src/super_rag/ragi/saved_project_search.py) · [primary_text.py](../src/super_rag/ragi/primary_text.py) · [worker_core.py](../src/super_rag/ingestion/worker_core.py) · [reasoning_settings.py](../src/super_rag/ragi/reasoning_settings.py) · [transport.py](../src/super_rag/retrieval/direct_scientific_answers/transport.py) · [science.py](../src/super_rag/retrieval/direct_scientific_answers/science.py) · [codex_cli.py](../src/super_rag/semantic/codex_cli.py) · [openai_compatible.py](../src/super_rag/semantic/openai_compatible.py)

[Return to the overview](#s0)

<a id="s2"></a>

## 2. Selection of evidence

RAGI first checks how much text the model can read. The limits apply to one answer. A Topic can contain many more papers.

```mermaid
flowchart TD
    subgraph here["2. Selection of evidence"]
        A0["Does all permitted text fit?"]
        A1["Rank paragraphs by meaning and keyword"]
        A2["Select matches and surrounding text"]
        A3["Verify text, locations and permissions"]
    end
    H(["No answer is displayed"])
    S4["4. Draft and references"]
    S3["3. Checks for missing evidence"]
    A0 -->|Yes, use it all| A3
    A0 -->|Search required| A1
    A1 -->|Matches available| A2
    A1 -->|No usable search| H
    A2 -->|Selection fits| A3
    A2 -->|No match fits| H
    A3 -->|Reading ready| S4
    A3 -->|Check for gaps| S3
    A3 -->|No verified text| H
```

### When the whole Topic fits

A reading can include up to 26 documents and 180,000 source characters including titles. The scientific request has a limit of 300,000 bytes of text encoded in UTF-8. For selection, RAGI reserves 48,000 bytes plus the length of the question for material outside the reading. Later drafts and checks still have to fit. If the permitted text fits, RAGI skips the ranking and initial gap check.

### When a selection is necessary

**Semantic search** compares the meaning of the question with indexed paragraphs. **Keyword search** ranks matching terms using a method called BM25. Both run locally. RAGI searches the complete question first. It can also search up to three distinct parts that you wrote, separated by line breaks or by a question mark and whitespace. A part must contain at least three words.

At **Select texts**, RAGI tries to include the leading matches from each search before adding context. RAGI tries a matching page for each paper, then complete papers with a high ranking. It considers other matching pages, opening pages and neighbouring pages as space permits. The optional passage reranker does not reorder this reading.

### How RAGI leaves room for methods

If a selection uses more than three quarters of the character allowance and leaves a paper incomplete, RAGI can defer likely bibliography pages in otherwise complete papers. It keeps the page headed References or Bibliography. On successive pages it looks for at least five lines with publication dates, comprising at least a quarter of the lines. A new heading or an interruption ends the sequence. A ranked hit in the sequence protects it. This estimate can be wrong. The text remains searchable.

### What reaches the writer

At **Read texts**, RAGI checks the original wording, source identity, version, location and permission. The model sees document letters, file names, page numbers and numbered lines in source order. Gaps in the numbers indicate omitted lines. Finding a paper does not guarantee that its methods reach the writer.

### Instructions and code

In topic_retrieval.py, find compares the complete reading with the limits. The functions questions, rank, select and reserve_context prepare a selection. In primary_text.py, _admit_originals verifies either reading. SEARCH_NOTE in reading.py warns the model when the selection may be incomplete.

**Code** · [topic_retrieval.py](../src/super_rag/ragi/topic_retrieval.py) · [primary_text.py](../src/super_rag/ragi/primary_text.py) · [original_table_text.py](../src/super_rag/ragi/original_table_text.py) · [reading.py](../src/super_rag/retrieval/direct_scientific_answers/reading.py) · [answer_detail.py](../src/super_rag/retrieval/answer_detail.py)

[Return to the overview](#s0)

<a id="s3"></a>

## 3. Checks for missing evidence

A result may depend on a definition, comparison group or time interval elsewhere in a paper. RAGI can search for that detail or ask the model to examine text it already has.

```mermaid
flowchart TD
    subgraph here["3. Checks for missing evidence"]
        A0["Identify the missing detail and its purpose"]
        A1["Search a paper or the permitted Topic"]
        A2["Consider rereading for the writer or reviewer"]
        A3["Verify additions and retain the earlier lines"]
        A4["Resume with the verified reading"]
    end
    H(["No answer is displayed"])
    S4["4. Draft and references"]
    S5["5. Scientific review"]
    A0 -->|Search possible| A1
    A0 -->|No eligible search| A2
    A1 -->|No new lines fit| A2
    A1 -->|More text fits| A3
    A2 -->|Outcome recorded| A4
    A3 -->|Sources confirmed| A4
    A3 -->|Source changed| H
    A4 -->|Draft or check| S4
    A4 -->|Resume review| S5
```

### Before drafting

**Check gaps** runs when the selected reading contains only part of at least one paper and there may be room to add text. Unselected papers alone do not trigger it. The model sees the question and the reading. It can propose up to three searches in one round. Each names a paper already in the reading or the permitted Topic and explains why the detail matters. This check is independent of **Additional scientific review**.

### During drafting and review

The writer and reviewer share up to two further enquiries, one question at a time. For a selected reading, RAGI can search the local indexes again. If no new lines enter the reading, **Reread texts** can draw attention to passages already supplied. This focused rereading is also possible when the whole Topic fits. Rereading notes can help locate evidence. The original lines must support the answer.

### How a search changes the reading

**Follow-up** shows the comparison with earlier results. RAGI checks the scope, ignores repeated searches and gives direct matches priority. Spare space can bring in an opening summary, text near a section heading, adjacent paragraphs or the start of the next page. The earlier source lines, document letters and locations must remain intact. A search that adds nothing cannot establish that the information is absent.

### Where the result goes

An initial check leads to drafting. When the writer supplies paragraphs with a request, RAGI keeps them for checking against the updated reading. If the writer supplied no paragraphs, it can try again. After a reviewer’s enquiry, the reviewer can reconsider the same draft. An unresolved request can instead lead to a correction or withholding. Once the reading grows, any earlier approval is insufficient.

### Instructions and code

In decisions.py, check_gaps starts the initial enquiry. The functions investigate and seek handle a writer’s or reviewer’s request. In topic_follow_up.py, expand limits the search to authorised papers. In science.py, reread and retain handle a focused reading. The model cannot grant itself access to another document.

**Code** · [decisions.py](../src/super_rag/retrieval/direct_scientific_answers/decisions.py) · [topic_follow_up.py](../src/super_rag/ragi/topic_follow_up.py) · [primary_text.py](../src/super_rag/ragi/primary_text.py) · [science.py](../src/super_rag/retrieval/direct_scientific_answers/science.py) · [curation.py](../src/super_rag/retrieval/direct_scientific_answers/curation.py)

[Return to the overview](#s0)

<a id="s4"></a>

## 4. Draft and references

The writer proposes paragraphs and source locations. RAGI turns them into the numbered answer that the reviewer will check and the reader may receive.

```mermaid
flowchart TD
    subgraph here["4. Draft and references"]
        A0["Write or resume a draft"]
        A1["Check the format and cited lines"]
        A2["Check the remaining writing attempts"]
        A3["Number the references and link the evidence"]
        A4["Keep the draft for repair"]
    end
    S3["3. Checks for missing evidence"]
    H(["No answer is displayed"])
    S5["5. Scientific review"]
    S6["6. Corrections"]
    A0 -->|Draft supplied| A1
    A0 -->|No paragraphs| A2
    A0 -->|Writer asks| S3
    A1 -->|Checks pass| A3
    A1 -->|Problem found| A4
    A2 -->|Retry| A0
    A2 -->|Exhausted| H
    A3 -->|References ready| S5
    A4 -->|Format or links| S6
```

### What the writer should explain

At **Draft**, RAGI asks the writer to state the main finding first, explain how the evidence fits together and draw a conclusion that answers the question. In a comparison, the writer should establish what each study measured and under which conditions. A useful partial answer can explain a finding and identify a point the evidence leaves unresolved. Each paragraph needs its own support.

### How RAGI checks the references

RAGI checks the display limits and resolves the cited lines. A continuous range across a page boundary can be split into separate references without losing any of its lines. A missing line inside a range requires attention. The limits are 100 distinct supporting lines per paragraph and 600 for the whole answer.

A number in Chat can refer to a page used by several paragraphs. Each paragraph retains its own set of supporting lines. The reviewer can therefore check which lines justify that particular statement. A valid location alone cannot establish that a claim is true.

### When drafting resumes

After a repair, RAGI checks the changed draft. Returning to this stage need not produce another draft from scratch. If the same answer with the same reading and supporting lines recurs after an attempted correction, RAGI can stop the cycle.

### Instructions and code

The write function in science.py uses reading advice, CHAT_ANSWER, CHAT_STRUCTURE and CITATIONS. Applied Topic guidance reaches the writer separately. In decisions.py, bind coordinates format_text, fix_references and any permitted local edit. In manuscript.py, present ties each paragraph to its evidence and reference numbers.

**Code** · [science.py](../src/super_rag/retrieval/direct_scientific_answers/science.py) · [reading.py](../src/super_rag/retrieval/direct_scientific_answers/reading.py) · [decisions.py](../src/super_rag/retrieval/direct_scientific_answers/decisions.py) · [reference_repair.py](../src/super_rag/retrieval/direct_scientific_answers/reference_repair.py) · [manuscript.py](../src/super_rag/retrieval/direct_scientific_answers/manuscript.py)

[Return to the overview](#s0)

<a id="s5"></a>

## 5. Scientific review

The reviewer examines the actual wording and references in a separate model request. RAGI also checks quantities, quotations and citation locations in software. The writer and reviewer use the same model and can make the same mistake.

```mermaid
flowchart TD
    subgraph here["5. Scientific review"]
        A0["Consider extra questions on the first review only"]
        A1["Test the claims against their citations and the reading"]
        A2["Check the judgement, calculations and edit locations"]
        A3["Keep the complete or useful partial answer"]
    end
    S3["3. Checks for missing evidence"]
    H(["No answer is displayed"])
    S6["6. Corrections"]
    S8["8. Delivery in Chat"]
    S7["7. Review of Topic guidance"]
    A0 -->|With or without suggestions| A1
    A1 -->|Judgement returned| A2
    A1 -->|Reviewer asks| S3
    A2 -->|Approved| A3
    A2 -->|Reassess| A1
    A2 -->|Cannot verify| H
    A2 -->|Correction needed| S6
    A3 -->|Approved without guidance| S8
    A3 -->|Approved with guidance| S7
```

### What Additional scientific review adds

This setting is on by default. Once the answer has references, **Prepare questions** can use one extra call. It receives only the research question. Of up to eight proposed parts, RAGI passes at most four essential or important questions to the first reviewer. The proposed search terms, priorities and explanations stay out of that review.

The suggestions supply no evidence and cannot require a correction. The writer, editor and later reviews do not receive the list. If time, calls or space are tight, RAGI gives priority to the ordinary review and the evidence. Empty or invalid suggestions can be set aside. Switching the setting off keeps all the required checks.

### What the reviewer checks

At **Review**, the reviewer compares each paragraph with the question, its own cited lines and the wider reading. It tests plausible alternative explanations, including differences in time, population, treatment, measurement and uncertainty. A ratio of two estimates can be arithmetically sound even when the studies use incompatible definitions. The scientific review has to judge that distinction.

The reviewer can ask for evidence. It should identify all consequential errors and omissions together and specify the sentences or citations that need correction. Preferences about additional detail alone cannot justify an edit.

### What the software checks

Recognised quotations must match the cited text exactly. RAGI checks declared calculations against their inputs, units and displayed results. It also checks some repeated measurements against the lines cited by each paragraph. A reviewer can misread a number or declare a calculation used only to check the prose. It can reconsider the unchanged answer. Software cannot establish the meaning of every number.

### What counts as approval

The reviewer must judge the answer complete or usefully partial. There must be no open request for evidence, mandatory correction or unresolved software fault. A partial answer should state what remains uncertain. A judgement to withhold can be reconsidered if the reviewer requested evidence and the enquiry succeeds.

### Instructions and code

In transport.py, plan makes the question-only request. In review_questions.py, prepare checks the reply and Prepared.advice selects the questions. In decisions.py, assess supplies them once, even if the reviewer retries. In science.py, REVIEW and CHAT_REVIEW specify the assessment and SCOPE requests edit locations. The functions measure and approved in decisions.py combine the scientific and software checks.

**Code** · [review_questions.py](../src/super_rag/retrieval/direct_scientific_answers/review_questions.py) · [transport.py](../src/super_rag/retrieval/direct_scientific_answers/transport.py) · [decisions.py](../src/super_rag/retrieval/direct_scientific_answers/decisions.py) · [science.py](../src/super_rag/retrieval/direct_scientific_answers/science.py) · [manuscript.py](../src/super_rag/retrieval/direct_scientific_answers/manuscript.py) · [checks.py](../src/super_rag/retrieval/direct_scientific_answers/checks.py) · [quantities.py](../src/super_rag/retrieval/direct_scientific_answers/quantities.py)

[Return to the overview](#s0)

<a id="s6"></a>

## 6. Corrections

RAGI limits each repair to the affected text or references. An editor can ask for permission to make a wider change. The reviewer then reconsiders the unchanged answer.

```mermaid
flowchart TD
    subgraph here["6. Corrections"]
        A0["Identify what can change"]
        A1["Ask the editor for specific changes"]
        A2["Repair the format or references within the allowance"]
        A3["Check the change against its permitted scope"]
        A4["Preserve the evidence and outstanding checks"]
    end
    S5["5. Scientific review"]
    H(["No answer is displayed"])
    S4["4. Draft and references"]
    A0 -->|Scientific issue| A1
    A0 -->|Format or links| A2
    A1 -->|Edit proposed| A3
    A1 -->|Request wider edit| S5
    A2 -->|Repair proposed| A3
    A3 -->|Change accepted| A4
    A3 -->|Retry within allowance| A0
    A3 -->|Cannot repair| H
    A4 -->|Recheck changes| S4
```

### Format and references

Before scientific review, a display problem can lead to a change in the affected paragraphs. For a reference problem, RAGI first tries to correct the links at **Fix references** while keeping the wording. If this fails and sufficient support can still be identified, the editor can try once to split or qualify the affected text. The revised paragraphs must pass both checks again.

### Scientific edits

The reviewer identifies the affected sentences and which cited lines may be removed. The editor sees the question, evidence, draft and objections. It can propose replacement sentences and citation changes. A citation-only repair leaves the wording intact. An original line stays linked unless the reviewer permits its removal and the editor asks to remove it.

RAGI inserts the replacements into the original text from the last position to the first. It compares the protected wording and source locations directly and checks a SHA-256 digest before and after the change. These checks can detect an unintended change outside the edit. They cannot establish that an unchanged sentence still has the same meaning in context.

### Wider changes

A date in the results may also affect the conclusion. The reviewer can authorise several sentences or allow a paragraph to be split, replaced or removed. If the editor needs more scope, it must ask without changing the draft. Each request must add a location or permission. The reviewer checks the outstanding objections again. The request itself grants no permission.

### Numerical repairs

If a calculation still fails, the reviewer can be asked to locate the affected sentences. Identifying them cannot clear the error. The editor can state the quantities the study reports and remove an unsupported derivation and any conclusion that depends on it. Changing another paragraph cannot clear the original failure.

### What the next review sees

After **Revise**, RAGI checks the entire revised answer again. The reviewer can see which paragraphs retained their wording and support, and how often individual sentences changed. When guidance is off, it can compare the affected paragraphs with their earlier wording and sources. The editor can receive up to three earlier concerns per affected paragraph when space permits.

### Instructions and code

In decisions.py, revise tracks repeated problems and requests for permission. In science.py, LINK requests replacement references and LOCAL_EDIT specifies the permitted changes. In sentence_edits.py, validate checks the targets, prepare reconstructs the text and Guard.check compares protected content. The changed answer returns to bind and assess.

**Code** · [decisions.py](../src/super_rag/retrieval/direct_scientific_answers/decisions.py) · [science.py](../src/super_rag/retrieval/direct_scientific_answers/science.py) · [sentence_edits.py](../src/super_rag/retrieval/direct_scientific_answers/sentence_edits.py) · [reference_repair.py](../src/super_rag/retrieval/direct_scientific_answers/reference_repair.py) · [source_bound_spans.py](../src/super_rag/retrieval/source_bound_spans.py)

[Return to the overview](#s0)

<a id="s7"></a>

## 7. Review of Topic guidance

Topic guidance can shape the draft and corrections. Once an answer passes scientific review, RAGI may check which preferences it addressed and consider one extra paragraph.

```mermaid
flowchart TD
    subgraph here["7. Review of Topic guidance"]
        A0["Keep the approved answer and assess guidance"]
        A1["Insert one supported paragraph and verify its references"]
        A2["Recheck the science and guidance coverage"]
        A3["Keep the original answer"]
        A4["Confirm the approval and sources still hold"]
    end
    S8["8. Delivery in Chat"]
    H(["No answer is displayed"])
    A0 -->|Addition possible| A1
    A0 -->|No addition| A3
    A1 -->|References valid| A2
    A1 -->|Addition rejected| A3
    A2 -->|Improved| A4
    A2 -->|No verified gain| A3
    A3 -->|Original retained| A4
    A4 -->|Approved version| S8
    A4 -->|Approval invalid| H
```

### Which tasks receive guidance

You can enable guidance for one Topic or omit it for one question. The writer, editor and guidance check receive the selected revision. RAGI leaves it out of the scientific review, planning, gap check, focused rereading and reference-only requests. The reviewer still reads the resulting answer and original evidence. Guidance cannot authorise another document or provide evidence for a scientific claim.

### How an addition is assessed

At **Guidance**, RAGI checks which sections of the guidance the answer covers. If a section was omitted and the allowance permits, RAGI can insert one supported paragraph before the conclusion or after a single paragraph. It preserves the other paragraphs and their sources.

The expanded answer needs valid references and a fresh scientific review without the guidance. A final coverage check must find at least one change from omitted to discussed and no other change in coverage. A complete answer must remain complete.

### When RAGI keeps the original

If there is no room or the proposed addition fails these checks, RAGI keeps the approved answer while its sources and approval remain valid. A cancellation, changed source or hard limit can still prevent delivery. The Topic guidance note in Chat reports whether coverage could be checked.

### Instructions and code

In science.py, GUIDED_ROLES controls which tasks receive preferences. In decisions.py, review_context also excludes the writer’s notes from a guided scientific review. The functions consider_guidance and check_coverage test the optional addition. In guided_question.py, full_text_notes prepares the coverage summary for Chat.

**Code** · [science.py](../src/super_rag/retrieval/direct_scientific_answers/science.py) · [decisions.py](../src/super_rag/retrieval/direct_scientific_answers/decisions.py) · [topic_guidance.py](../src/super_rag/ragi/topic_guidance.py) · [guided_question.py](../src/super_rag/ragi/guided_question.py) · [primary_text.py](../src/super_rag/ragi/primary_text.py)

[Return to the overview](#s0)

<a id="s8"></a>

## 8. Delivery in Chat

Chat checks that the message it is about to save matches the approved answer, sources and numbered references. You can inspect the result and decide whether to ask another question.

```mermaid
flowchart TD
    subgraph here["8. Delivery in Chat"]
        A0["Match the question, approval and sources"]
        A1["Compare the proposed and approved displays"]
        A2["Restore the approved display"]
        A3["Check the final message and save it"]
    end
    H(["No answer is displayed"])
    D(["Complete or partial answer in Chat"])
    S1["1. Question and Topic"]
    A0 -->|Match| A1
    A0 -->|Mismatch| H
    A1 -->|Already identical| A3
    A1 -->|Difference| A2
    A2 -->|Restored| A3
    A2 -->|Cannot restore| H
    A3 -->|Message verified| D
    A3 -->|Check failed| H
    D -->|New question| S1
```

### What reaches Chat

At **Final checks**, RAGI compares the question, source version, wording, citations, outcome, guidance notes and any search summary with the approved records. If RAGI cannot confirm the match, it keeps the draft out of Chat. A report about the limitation can still appear.

### What the final check can repair

While preparing the message, RAGI compares its reconstruction with the approved presentation. If that reconstruction differs or cannot be built, RAGI can restore the approved copy. The display check permits at most two restorations. This operation cannot rewrite a scientific statement, substitute a source or waive the final checks.

### What the reader can inspect

Open a numbered reference to check the passage and page. For a selected reading, expand the search summary to compare the papers searched, the text supplied and the papers cited. A page listed in the selection may contribute only a few lines. **How RAGI built this answer** records the steps taken. For a withheld draft, look for **How RAGI handled this question**.

### What a partial answer means

A partial answer can still settle an important part of the question. Chat invites you to ask about the uncertainty that remains. Any new question starts another reading. Asking it is separate from extending a running job or checking evidence during review.

### Instructions and code

In primary_text.py, Display.guard checks the sources and model records. Display.restore can recover the approved presentation. Display.check verifies the final message. In runtime.py, _finalize_saved_chat checks the selection and completes publication. The progress labels come from full_text_progress.py and chat.js.

**Code** · [primary_text.py](../src/super_rag/ragi/primary_text.py) · [runtime.py](../src/super_rag/ragi/runtime.py) · [full_text_progress.py](../src/super_rag/ragi/full_text_progress.py) · [chat_time_budgets.py](../src/super_rag/ragi/chat_time_budgets.py) · [time_extension.py](../src/super_rag/runtime/time_extension.py) · [chat.js](../src/super_rag/ragi/static/chat.js)

[Return to the overview](#s0)

<a id="limits"></a>

## How failures are handled

### A recoverable drafting problem

After an empty draft the writer can try twice more. Formatting and reference repair each allow up to two corrective attempts in their own checks. If link repair fails, one local wording change may still be possible. Its new text and references must pass the checks again.

### An uncertain review or a scientific error

Rechecking a calculation does not use up the two further attempts to locate the affected sentences. For a scientific correction, the editor has up to two attempts for the current set of problems. The allowance can restart if the reviewer identifies a different paragraph, type of objection, sentence selection or failed calculation. Changing a sentence number alone cannot reset the same numerical fault. Up to two distinct requests for wider permission can be considered per unchanged draft. A valid request leaves the edit allowance intact. All model calls still count towards the question limit.

### A question needs more model calls

Chat initially permits up to 16 model calls. It can ask for permission earlier when few tokens remain or the next operation needs several calls. **Continue answer** adds up to four calls, 400,000 input tokens and 24,000 output tokens for this question. The work resumes from the current step. This permission leaves the time limit unchanged.

### A question needs more time

The default is 60 minutes. Chat can pause and offer extra minutes for search or reasoning. You can extend the time or stop. Extra time cannot enlarge a single prompt, override permissions or make a failed scientific check pass.

### A question cannot proceed

Cancellation, changed sources, a repeated request, an unavailable model or an exhausted allowance can stop work. If a useful answer cannot be verified, Chat can report the problem without showing the draft. A withheld answer alone cannot tell you whether the evidence is absent, was missed in the search or was misinterpreted.
