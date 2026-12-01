---
license: cc-by-4.0
language:
- uz
- ru
pretty_name: lex.uz legislation (Uzbekistan) — full-text documents
size_categories:
- 10K<n<100K
task_categories:
- text-retrieval
- question-answering
- text-generation
tags:
- legal
- law
- uzbekistan
- uzbek
- russian
- legislation
- lex.uz
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*.parquet
---

# lex.uz legislation — full-text documents

**77,048 legal documents** of the Republic of Uzbekistan collected from [lex.uz](https://lex.uz), the National Database
of Legislation, between 2026-11-07 and 2026-11-08: codes, laws, presidential decrees and resolutions, government resolutions,
ministry orders, international treaties and court decisions, in Uzbek (Latin and Cyrillic) and Russian.
One row = one document (one language edition), with its metadata and its full text. The text is **not chunked**.

**Source and attribution:** all texts come from lex.uz. lex.uz is the official, authoritative source; this dataset is
an unofficial copy made for research, search and NLP. Always check the current wording on lex.uz before relying on a
document. When you use this dataset, please credit "lex.uz — National Database of Legislation of the Republic of
Uzbekistan". The license (CC BY 4.0) covers this compilation; the legal texts themselves are official documents.

## Fields

| field | description |
|---|---|
| `lex_id` | lex.uz document id |
| `url` | link to the document on lex.uz |
| `language` | `uz-Latn`, `uz-Cyrl` or `ru` |
| `title` | document title |
| `doc_type` | kodeks, qonun, farmon, qaror, buyruq, xalqaro_shartnoma, sud_qarori, … (`boshqa` = other) |
| `doc_role` | `base` (a normative act) or `amending` (an act that only amends or repeals others) |
| `status` | `amalda` (in force) or `kuchini_yo'qotgan` (lost force), from the lex.uz page header |
| `adoption_date`, `entry_date`, `edition_date`, `lost_force_date` | ISO dates from the lex.uz header (`edition_date` = current edition) |
| `number`, `issuer` | document number and issuing body, when given |
| `other_language_ids` | lex.uz ids of the other language editions of the same document |
| `topics` | lex.uz subject classifier entries |
| `warnings` | lex.uz notices shown above the text (e.g. lost force) |
| `text` | full text in reading order: titles, sections, chapters, articles, items, annexes, footnotes and editorial notes; tables as rows with cells separated by ` \| ` |
| `n_chars` | length of `text` |
| `fetched_at` | date the page was downloaded |

## Contents

Total text: 1,008 million characters. Documents with almost no text (< 200 characters, e.g. PDF-only
or scanned acts): 1,110.

| language | documents |
|---|---|
| uz-Latn | 43,744 |
| ru | 33,231 |
| uz-Cyrl | 73 |

| status | documents |
|---|---|
| amalda (in force) | 48,941 |
| kuchini_yo'qotgan (lost force) | 28,107 |

| role | documents |
|---|---|
| base | 58,559 |
| amending | 18,489 |

| type | documents |
|---|---|
| qaror | 46,429 |
| boshqa | 8,420 |
| buyruq | 6,956 |
| qonun | 5,319 |
| farmon | 3,629 |
| xalqaro_shartnoma | 2,422 |
| sud_qarori | 1,612 |
| nizom | 649 |
| tartib | 502 |
| yoriqnoma | 499 |
| qoidalar | 308 |
| farmoyish | 234 |
| kodeks | 64 |
| konstitutsiya | 5 |

## How it was collected

A polite crawler (asynchronous, at most 4 requests per second, identified by its User-Agent) started from document
lists and followed links between documents. Latin pages (`/uz/docs/-ID`) were fetched first, with a fallback to the
plain address (`/docs/ID`) for documents without a Latin edition (mostly Russian). Site navigation and widgets are
removed; status and dates come from the structured header of each page. Language of plain-address pages is detected
from the text.

## Limitations

- A snapshot: laws change often; `edition_date` shows which edition was captured.
- Coverage is what the crawler could reach by links; it is large but not guaranteed complete.
- Some documents are published on lex.uz only as PDF or images: their `text` is (almost) empty.
- `doc_type` / `doc_role` are derived from the title and form of the act and can be wrong for unusual documents.
- Uzbek documents use several apostrophe characters for o‘/g‘ (ʻ ‘ ' `); the text is kept as published.

## Example

```python
from datasets import load_dataset
ds = load_dataset("Alii2004/lexuz-legislation", split="train")
in_force_codes = ds.filter(lambda r: r["doc_type"] == "kodeks" and r["status"] == "amalda")
print(in_force_codes[0]["title"], in_force_codes[0]["url"])
```
