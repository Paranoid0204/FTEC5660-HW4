# FTEC5660-HW4 — Retrieval for a financial RAG assistant

This repository contains my solution to Homework 4. The five graded functions are implemented in
`hw4.py`; everything below the `Provided code below` line is untouched.

## Files

| File | Purpose |
|---|---|
| `hw4.py` | `table_to_text`, `chunk_document`, `parse_query`, `build_index`, `retrieve` |
| `evaluate.py` | local scorer for Tasks 1.1–3 (no LLM calls) |
| `ablation.py` | Task 5 ablation, writes `ablation_results.csv` |
| `proxy_reader.py` | no-key fallback: a deterministic reader used by `ablation.py --generator proxy` |
| `run_proxy.py` | runs the pipeline with the deterministic reader, writes `results_proxy.csv` |
| `results.csv` | the real end-to-end run on `public_test` (Tasks 1.1–4, 75.0/75) |
| `results_proxy.csv` | the same pipeline with the no-key reader, for comparison |
| `ablation_results.csv` | the numbers in the ablation table (real generator) |

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env      # never commit this file
python3 hw4.py --data-folder public_test          # writes results.csv
```

The retrieval-side checks and the no-key ablation run without a key:

```bash
python3 evaluate.py --data-folder public_test                   # Tasks 1.1, 1.2, 2.1, 2.2, 2.3, 3
python3 ablation.py --data-folder public_test --generator proxy  # B0 and V1–V5, deterministic reader
```

With a key, the real generator runs are:

```bash
python3 hw4.py --data-folder public_test                         # results.csv, Tasks 1.1–4
python3 ablation.py --data-folder public_test --generator llm    # B0 and V1–V5, real generator
```

## Submitting

Fork `hz0567/FTEC5660-HW4` on GitHub, then point this local repository at your fork and push:

```bash
git remote add origin https://github.com/<your-username>/FTEC5660-HW4.git
git push -u origin main
```

The instructor's repository is already configured as `upstream`, so `git fetch upstream` still works.
Paste the public repository URL into Blackboard. The repository must stay public during grading.
`.env`, `.venv` and `*.pkl` are ignored by `.gitignore`; `results.csv` is committed so the public
run can be checked against the report.

**Task 4 measurement.** The fixed generator is `deepseek-v4-flash` and needs a DeepSeek key. The
submitted `results.csv` and the ablation table were produced with the real generator:
`python3 hw4.py --data-folder public_test` made 46 generator calls (68,555 input and 160 output
tokens, about USD 0.0104) and scored 75.0/75. `--generator proxy` is a no-key fallback that replaces
the generator with a deterministic reader; it is useful for iterating on retrieval, but the numbers
in the report are the real ones.

---

# Homework 4 solution

## Pipeline

```mermaid
flowchart LR
    A[HTML document] --> B[Table parser<br/>grid with rowspan/colspan]
    A --> C[Section walker<br/>h1/h2/h3 + paragraphs + lists]
    B --> D[table_to_text<br/>caption + one line per row]
    C --> E[Chunker]
    D --> E
    E --> F[Documents with metadata<br/>source, company, fiscal_year, doc_type,<br/>section, block, content_type]
    F --> G[Unit index<br/>one BM25 unit per table row / paragraph]
    Q[Question] --> H[parse_query<br/>companies, fiscal_year, doc_type]
    H --> I[Metadata filter<br/>company + doc type + supported year]
    G --> I
    I --> J[Score units, aggregate to chunks<br/>year boost, label boost, table boost]
    J --> K{Per-company slots<br/>for comparisons}
    K --> L{Abstention checks<br/>company / year / content term}
    L -- cannot answer --> M["return empty list → NOT_FOUND"]
    L -- can answer --> N[≤ 5 chunks, best first]
    N --> O[Fixed generator<br/>deepseek-v4-flash]
```

**What the pipeline does and why.** The HTML is parsed with BeautifulSoup, but not with `get_text()`:
each `<table>` is rebuilt into a rectangular grid honouring `rowspan`/`colspan`, then rendered by
`table_to_text` as a caption line followed by one line per table row, with every value carrying its
row label and its column header (`Revenue | 2025: 2,710.4 | 2024: 2,629.1`). This keeps the two
things a lexical retriever and the generator need — the row label and the year — next to the value;
a flat text dump loses both. The rest of the document is walked in order, tracking the current
`h2`/`h3`, and grouped into chunks of at most 1,500 characters. Each chunk is either a block of
paragraphs from one section or one table (split by rows only if it is too long), and every chunk
carries `source`, `company`, `fiscal_year`, `doc_type`, plus `section`, a `block` id and a
`content_type`. The section title and a one-line metadata header are prepended to the chunk text,
so a table row is still attributable to a company, a year and a section when it is read in
isolation. `build_index` does not index chunks directly: it indexes *units* — one table row or one
paragraph — with a small financial tokenizer (lower-casing, thousands separators removed, plural /
`-ing` / `-ed` stemming, and synonyms such as *sales → revenue*, *headcount → employee*,
*borrowings → borrowing*). A chunk's score is the best score among its units, so a query about
"long-term borrowings" is won by the row that actually says "Long-term borrowings", not by a long
balance sheet that merely contains the word somewhere. `retrieve` first removes the company names
from the query tokens, then calls `parse_query` and restricts the candidates to the named
companies, the asked document type, and the documents that can state the asked year (an FY2024
report states 2024 and 2023; an FY2025 report states 2025 and 2024; a research report states
FY2024A–FY2027E; an earnings call states FY2025 and the FY2026 guidance). For a comparison the same
number of slots is reserved for each company, so five chunks can never all come from one side. A
year boost, a row-label/query overlap boost and a small table boost break the remaining ties.
Finally, `retrieve` abstains in three cases: none of the named companies is in the corpus, the
asked year is outside what that document type covers (e.g. FY2021 or FY2022), or a distinctive
content word of the question (e.g. *lobbying*, *carbon offset*, *churn*, *single*) appears in no
retrieved chunk, which is how an undisclosed figure is recognised.

## Result on public_test

The final configuration scores **100% on Task 1.1, 1.2, 2.1, 2.2, 2.3 and 4**, keeps 100% of the
answerable questions and rejects 100% of the unanswerable ones: **75.0/75**. The full run is
`results.csv`; `python3 evaluate.py` reproduces the retrieval-side numbers without a key.

## Ablation study (public test, 40 documents, 60 questions)

`B0` is the Tutorial-7 baseline: `get_text()`, `RecursiveCharacterTextSplitter`, required metadata
only, lower-cased whitespace BM25 top-5 over the whole corpus, no query parsing, never `[]`. Each
later row changes one component. The table is produced by `python3 ablation.py --generator llm`;
the raw file is `ablation_results.csv`.

| Variant | What changed | T1.1 tables | T1.2 docs | T2.1 non-empty | T2.2 parse | T2.3 recall@5 | T3 rejected | T4 answer acc. | Total /75 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | naive RAG baseline | 0% | 100% | 100% | 0% | 30.4% | 0% | 45.0% | 21.0 |
| V1 | + `table_to_text` for every table | 100% | 100% | 100% | 0% | 32.6% | 0% | 48.3% | 29.7 |
| V2 | + section/table-aware chunks with a metadata header | 100% | 100% | 100% | 0% | 82.6% | 0% | 85.0% | 49.2 |
| V3 | + `parse_query` metadata filtering and per-company retrieval | 100% | 100% | 100% | 100% | 91.3% | 0% | 91.7% | 63.3 |
| V4 | + financial tokenizer, row-level BM25 units, year/label boosts | 100% | 100% | 100% | 100% | 100% | 0% | 98.3% | 64.7 |
| V5 | + abstention (unknown company, uncovered year, missing content term) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 75.0 |

All Task 4 numbers are from the real `deepseek-v4-flash` generator; the retrieval columns come from
the same runs. The table script is `ablation.py --generator llm`.

### Analysis

* **B0 → V1 (table parsing).** `table_to_text` earns the whole Task 1.1 score, but on its own it
  moves recall only from 30% to 33% and answer accuracy from 45% to 48%. The reason is visible in
  the results: with fixed-size chunks, a table is still embedded in a long run of prose, so BM25's
  length normalisation dilutes the query terms, and the chunk that wins often contains a company
  name and a year but not the wanted row. The real generator is also better than expected at
  reading through noisy context, which is why the end-to-end effect of table parsing alone is
  smaller than the retrieval effect: its main value is the 8 Task 1.1 points and the precision of
  the table questions. Parsing the table is necessary but not sufficient; the retrieval unit has
  to change too.
* **V1 → V2 (structure-aware chunking).** Recall jumps to 83% and answer accuracy from 48% to
  85%. Keeping one table per chunk and putting the caption and the section title in the chunk
  header means a query for "employees at 31 December 2024" competes against the employees table,
  not against the chairman's letter. It also keeps every value on a line with its row label and
  its year column, so the generator no longer has to guess which of the two numbers on a line is
  the current year. This is the single largest end-to-end gain in the table.
* **V2 → V3 (query parsing and metadata filtering).** Recall rises to 91%, parse to 100%, and
  answer accuracy to 92%. Before this change most misses were entity-resolution errors:
  *Northgate Robotics* and *Northgate Payments* share a token, *Brightwater Software* and
  *Brightwater Energy* share a token, and every annual report mentions both 2024 and 2025.
  Filtering on `company`, `doc_type` and the supported years removes those candidates before BM25
  sees them. The per-company slot rule fixes the comparison questions, where the naive retriever
  returned five chunks of one company.
* **V3 → V4 (row-level units and scoring).** Recall reaches 100% and accuracy 98%. The important
  change is scoring a chunk by its best row rather than by its whole text: a balance sheet chunk
  contains dozens of numbers, so its aggregate score was dominated by whichever row happened to
  share the most frequent words. Scoring rows separately lets the "Total assets" row and the
  "Long-term borrowings" row win their own queries. The year boost on the exact-year report and
  the row-label overlap boost resolve the remaining wrong-column cases (for example a 2024
  question against an FY2025 report, where the 2024 column is the prior-year column).
* **V4 → V5 (abstention).** Task 3 goes from 0 to 10 with `kept = 100%` and `rejected = 100%` on
  the public set, and answer accuracy from 98% to 100%: the one question V4 still got wrong was an
  unanswerable one that it answered with a number; V5 returns `[]`, so the generator outputs
  `NOT_FOUND`. The three rules map directly onto the three families of unanswerable questions in
  the handout: a company that is not in the corpus (`Northgate Robotic Systems`, `Halcyon Air
  Cargo`), a year outside the library (`FY2021`, `FY2022`), and a figure that is not disclosed
  (lobbying expenses, carbon offset purchases, customer churn, revenue from the largest single
  customer). The third rule is deliberately conservative: it requires *all* distinctive question
  words to occur somewhere in the retrieved chunks, so a synonym miss cannot silently produce a
  confident wrong answer.

### Error analysis

The first end-to-end run with the real generator scored **96.7%**, not 100%: `q007` and `q035`
returned `NOT_FOUND`. Both are broker questions ("What investment rating does Kowloon Peak
Securities give ...", "What 12-month target price does BuyFin Capital set ..."). The rating and the
target price were in the retrieved chunks, and the company and year were right, but the broker's
name was not: in a research report the broker sits on its own first line (`<div class="broker">`),
which became a separate 130-character chunk, and that chunk does not match the metric words, so it
was not among the five. The generator checks that the passage answers the question *about the
entity named in the question*, found no mention of the broker, and abstained. The fix was to give
every research-report chunk a `Broker: ...` header (from the document's own first line). With that
one change the same run scored **100%**. This is the most useful error of the homework: the
retrieval metric was already 100%, because the evidence `BUY` / `61.16` was present, but the
*context* was incomplete for the entity the question named.

The other observed errors are the ones the ablation isolates:

1. **Same-prefix companies and the wrong year.** *Northgate Robotics* versus *Northgate Payments*
   and *Brightwater Software* versus *Brightwater Energy* are the hardest cases for BM25, and every
   annual report mentions both 2024 and 2025. Before the metadata filter (V2, 83% recall) these
   produced most of the misses. The fact that the generator still answered 85% of questions from
   those chunks shows that a strong reader can recover from some wrong-context noise, but the
   remaining errors are exactly the ones where the wrong company's number is plausible.
2. **Wrong column when both years are on the line.** In an FY2025 report the 2024 figure is the
   prior-year column, and a 2024 question can be answered from either report. The chunk labels
   every column (`31 December 2025: 241.6 | 31 December 2024: 215.7`) and the header names the
   document year, which is what makes V4 reach 98%; the remaining 2% is a reader choosing the
   first number on a line. This is why `retrieve` boosts the exact-year document and why the table
   text never prints a bare number.
3. **Undisclosed figures.** The content-term test catches *lobbying*, *carbon offset*, *churn* and
   *single customer* because those words do not occur in any report. A harder private case would
   be a metric whose words do occur but whose value does not, for example "dividend per share" in
   a report that discloses total dividends. The current rule would keep chunks there; an LLM
   answerability check would be the natural next step, at the cost of one model call per question.

Residual risks for the private set are the ones the public set cannot measure: a company name that
is a single word (the capitalised-span parser would treat it as an ordinary word unless it matches
a corpus company), a comparison with three or more companies (the five-chunk budget is tight), and
a research-report question whose broker appears under a different legal form than in the question.
The first two are parsing/selection issues, not retrieval-scoring issues; the pipeline is designed
so that a failure there becomes `NOT_FOUND` rather than a confident wrong number.

---

# Task 6: Reflection

**What kind of person would you want to be in that world?**
I would want to be the person who is trusted with the question that has not been asked yet. In a
world where agents can produce a competent answer to almost any well-posed question, the scarce
person is the one who notices that the question is wrong, that the data behind it is stale, or
that the number everyone is quoting comes from a footnote that says something else. I would want
to be curious in a way that is not delegated: to read the annual report myself when the summary
looks too clean, to sit with a confusing table until it makes sense, and to be willing to say "I
don't know yet" in a room where an agent has already produced a polished answer. That is a
temperament more than a skill, and it is the part of me I would least want to automate.

**Which of your current ambitions would still matter?**
The ambitions that are really about other people would still matter: building something a client
or a colleague can rely on, teaching a junior analyst to reason from evidence rather than from a
confident paragraph, and leaving a team that is better than it was when I joined. The ambitions
that are about being the fastest person to produce a first draft would matter much less. In
finance specifically, the ambition to understand *why* a business earns what it earns — not just
to retrieve the number — becomes more valuable, because the number is now the cheap part.

**What would you want to be known for beyond your productivity and professional achievements?**
For being fair when I have an advantage, for being generous with what I know, and for being
steady when something goes wrong. In this homework the temptation is to overfit to the public
test and report a perfect score. I tried to leave a report that says what was actually measured
and what was not. I would like to be known for that kind of honesty at a larger scale: someone
whose work can be checked, and who does not quietly change the definition of success when the
measurement gets inconvenient.

**What are you willing to struggle for, even when an AI agent could make the struggle unnecessary?**
I am willing to struggle with the problem formulation, with reading primary sources, and with
writing that has to be understood by a specific person rather than merely be correct. I am also
willing to struggle with the unglamorous parts — cleaning a table, checking a unit, reproducing a
number from two documents — because that is where I learn how the business actually works, and
because a system that has never been debugged by hand is a system I do not understand. I do not
think the struggle is valuable in itself, but the judgement it leaves behind is.

**What skills, qualities, or experiences would still make you valuable?**
Taste in problem selection; the ability to verify; domain knowledge deep enough to smell a wrong
number; the social skills to negotiate what "good" means with the people who will use the answer;
and the judgement to know when a fast approximate answer is appropriate and when it is not. In
FinTech, the regulatory and ethical context is part of the skill: knowing which questions may be
answered automatically, which need a human, and how to show your work when someone asks. The
experience of having been wrong in public, and having had to correct it, is also underrated.

**If your value is no longer determined primarily by what you can do, how will you define who you
are?**
By what I choose to pay attention to, by how I treat people when I have no instrumental reason
to, and by the standards I keep when nobody is checking. "What I can do" is a moving baseline; the
choices about what is worth doing, and for whom, are not. I would define myself less as a person
with a particular skill set and more as a person with a particular set of commitments: to evidence,
to the people I work with, and to the difference between a plausible answer and a true one.

**What should you start doing differently tomorrow?**
I will keep a short log of the questions I actually asked an agent, and what I did to check the
answer; the gaps in that log are the places where my judgement is being quietly outsourced. I will
also practise writing the *problem statement* before the prompt: one paragraph on what decision
the answer will inform, what would make it wrong, and what evidence would change my mind. And I
will spend more time on the parts of the work that do not produce a visible artifact — the data
check, the unit check, the second source — because those are the parts that still separate a
reliable answer from a fast one.
