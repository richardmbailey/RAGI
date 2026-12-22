# Known limitations and open questions

An answer can cite the right paper and still misinterpret a result. Start with the numbered reference. Check the original page for definitions, comparison groups and qualifications. Use the [answering diagram](docs/architecture.md) to locate the step that needs attention.

## Finding evidence in a large Topic

Chat can search a collection that is too large to read in full. A search can identify the right paper but miss a definition in its methods or a qualification in another section. The list of papers searched, selected and cited helps distinguish these cases. A failed search cannot establish that a result is absent.

- [ ] Measure how often important results and qualifications reach the writer across collections of hundreds or thousands of full papers. Check studies that use uncommon terms as well as those with many matches.
- [ ] Keep methods, definitions and time periods with the results they qualify. Check long bibliographies, appendices and methods that span pages or columns.
- [ ] Check whether a focused search answers the specific question that prompted it. Measure which new passages the writer uses, which are irrelevant and which useful passages the selection leaves out.
- [ ] Trace indexed paragraphs back to the complete source text. Pay particular attention to section headings, short lines, page breaks and text between columns.
- [ ] Reduce the memory and time needed to open a large Topic and to index additional papers. Check that reusing an index preserves document identities, permissions and search results.

## Reading numbers and scientific statements

The two PDF text readers can agree on the same incorrect symbol. Check equations, negative signs, exponents, units and table headings against the page. Captions and the text of a paper can support an answer. Inspect the figure yourself when the required value appears only in the graphic.

- [ ] Check mathematical symbols on [page 5 of the forest baseline study](publications/papers/mitigation-pathways/a238-bayesian-state-space-synthetic-control-method-for-deforestation-baseline-estimation-for-forest-carbon.pdf#page=5). An equals sign can appear as a fraction in extracted text. Check the fonts, symbols and numbers in the [China emissions inventory](publications/papers/mitigation-pathways/a250-comparison-of-emissions-inventories-of-anthropogenic-air-pollutants-and-greenhouse-gases-in-china.pdf) as well.
- [ ] Keep table headings, experimental groups, units and values together across line and page breaks. Check whether a quantity is measured, fitted, simulated or assumed.
- [ ] Verify the population, area, denominator and period behind each rate. For example, [Austin and colleagues, page 2](publications/papers/mitigation-pathways/a247-the-economic-costs-of-planting-preserving-and-managing-the-worlds-forests-to-mitigate-climate-change.pdf#page=2) report an average over 2015–2055. A rate for 2055 alone would answer a different question.
- [ ] Distinguish a value reported in the paper from a calculation using the same numbers. Check units implied by adjacent lines, quantities expressed in millions, reversed comparisons and changes of scale.
- [ ] Check that each citation includes the complete claim, including which change was significant and which observation or sample it describes.

## Checking and correcting an answer

The writer and reviewer can both overlook a qualification. A revision can preserve a sentence word for word while changing its meaning through an edit elsewhere. A useful partial answer may leave a subsidiary question unresolved.

- [ ] Measure missed scientific errors and unnecessary corrections separately. Include correct answers, plausible alternative readings and deliberately altered claims. Check whether the reviewer gives the right reason for each decision.
- [ ] Check whether revisions preserve the explanation, important uncertainties, citations and alternative hypotheses. Reassess dependent claims when a date, unit, group or assumption changes.
- [ ] Compare answers with [Additional scientific review](docs/using-ragi.md#additional-scientific-review) on and off. Hold the evidence constant and assess scientific usefulness, completeness, time and model usage separately.
- [ ] Distinguish evidence missed by the search from evidence supplied to the writer but overlooked. Check when review prevents an error and when it withholds a defensible partial answer.
- [ ] Check whether requests for more time or model calls preserve the same sources and decisions across pauses, reconnection and cancellation.
- [ ] Assess local reasoning models on questions that require several papers. Passing the connection check does not establish that a model can produce and verify a scientific answer.

## Installation and recovery

A copied library may need to rebuild its search indexes. [Back up the whole library](docs/installation.md#back-up-move-or-update) and check the selected folder before opening it.

- [ ] Verify installation on Macs with different configurations, including a new user account without the required software. Check declined setup, unavailable model access, PDF processing, saving and reopening a Topic.
- [ ] Check restoration from complete and incomplete backups. Require each reused index to match the saved text, source permissions and search settings.
- [ ] Check the publication credits, links, licences and source files whenever the [catalogue](publications/README.md) changes.

To report a problem, include the question, the relevant public source and page, and the discrepancy you found. Follow the [reporting guidance](SECURITY.md) for sensitive material.
