---
license: apache-2.0
language:
- uz
- ru
multilinguality: multilingual
task_categories:
- text-retrieval
- text-generation
- fill-mask
tags:
- legal
- law
- uzbekistan
- lex.uz
- legislation
- cyrillic
- latin
pretty_name: Uzbek Legal Corpus v1 (Codes + Constitution)
size_categories:
- 10K<n<100K
dataset_info:
- config_name: articles
  features:
  - name: id
    dtype: large_string
  - name: act_group_id
    dtype: large_string
  - name: doc_id
    dtype: int64
  - name: doc_title
    dtype: large_string
  - name: doc_type
    dtype: large_string
  - name: doc_number
    dtype: large_string
  - name: doc_date
    dtype: large_string
  - name: version_date
    dtype: large_string
  - name: status
    dtype: large_string
  - name: part
    dtype: large_string
  - name: chapter
    dtype: large_string
  - name: article_number
    dtype: large_string
  - name: article_title
    dtype: large_string
  - name: article_text
    dtype: large_string
  - name: amendment_note
    dtype: large_string
  - name: cross_references
    dtype: large_string
  - name: language
    dtype: large_string
  - name: script
    dtype: large_string
  - name: okoz_codes
    list: string
  - name: tsz_codes
    list: string
  - name: source_url
    dtype: large_string
  - name: n_tokens
    dtype: int64
  - name: quality_flag
    dtype: large_string
  splits:
  - name: train
    num_bytes: 58285599
    num_examples: 21021
  download_size: 15801507
  dataset_size: 58285599
- config_name: documents
  features:
  - name: doc_id
    dtype: int64
  - name: act_group_id
    dtype: large_string
  - name: doc_title
    dtype: large_string
  - name: doc_type
    dtype: large_string
  - name: language
    dtype: large_string
  - name: script
    dtype: large_string
  - name: version_date
    dtype: large_string
  - name: article_count
    dtype: int64
  - name: full_text
    dtype: large_string
  splits:
  - name: train
    num_bytes: 36192734
    num_examples: 63
  download_size: 11511621
  dataset_size: 36192734
- config_name: parallel_uz_ru
  features:
  - name: act_group_id
    dtype: large_string
  - name: article_number
    dtype: large_string
  - name: doc_title
    dtype: large_string
  - name: text_uz
    dtype: large_string
  - name: text_ru
    dtype: large_string
  splits:
  - name: train
    num_bytes: 21096325
    num_examples: 6922
  download_size: 7001915
  dataset_size: 21096325
configs:
- config_name: articles
  data_files:
  - split: train
    path: articles/train-*
- config_name: documents
  data_files:
  - split: train
    path: documents/train-*
- config_name: parallel_uz_ru
  data_files:
  - split: train
    path: parallel_uz_ru/train-*
---
# Uzbek Legal Corpus v1 (Codes + Constitution)

**This is a research corpus of published Uzbek legislation — a *pinned consolidated snapshot*, not a live legal database. It is NOT legal advice and NOT an authoritative legal source. The authoritative source is [lex.uz](https://lex.uz). Always verify the current, in-force text there before relying on any provision.**

A cleaned, article-structured corpus of the codes of Uzbekistan plus the Constitution, sourced from [Lex.uz](https://lex.uz) — the National Database of Legislation of Uzbekistan, maintained by the "Adolat" National Legal Information Center under the Ministry of Justice. Each act is captured, where available, in three language/script versions — Uzbek (Latin), Uzbek (Cyrillic), and Russian — and the dataset ships an aligned Uzbek/Russian parallel slice.

---

## Motivation

Uzbek is a low-resource language for NLP, and Uzbek *legal* text is harder still: it is published across two scripts (Latin and Cyrillic) plus Russian, it is deeply hierarchical (document → part → chapter → article), and the source HTML mixes the legal text with editorial chrome, amendment notes, and classifier metadata. Most downstream uses — retrieval, RAG, fine-tuning, fill-mask pretraining — want the *article* as the unit, with its document context attached and the noise removed. That structuring is exactly what is missing from the freely available data.

This corpus was built as the data layer behind **AI Huquqshunos**, a legal-assistant project for Uzbek users. The product needed a clean, retrievable, article-level legal corpus that did not exist in usable form, so it was built — and then open-sourced as a dataset in its own right. The short version: built the product, then open-sourced the dataset class behind it.

### Where this sits relative to what already exists

To be clear and honest: this is **not** the first or only Uzbek legal dataset on the Hub, and it is **not** the first to scrape Lex.uz. Several already exist, for example:

| Dataset | Approx. size | Notes |
|---|---|---|
| `AsrorAsr/lexuz-legal-documents` | ~27k docs | metadata only, no full text, no card, no license |
| `ninetydevuz/lex-uz-legal-text-scaping` | ~10k docs | full text, Apache-2.0, but empty README and uncleaned page dumps |
| `Sohiba01/uzbek-legal-ir` | ~52k rows | no dataset card |
| `AsrorAsr/uzbek-legal-dataset` | ~1.2k rows | Criminal Code only |
| `Mehriddin1997/lex-uzbek-laws` | 307 docs | the one with a genuine dataset card |

What this dataset adds, stated plainly, is **engineering and documentation quality**, not a coverage record:

- **Cleaned and normalized text** — UI chrome and button bars stripped, whitespace collapsed, Unicode NFC-normalized, not raw page dumps.
- **Explicit article-level hierarchy** — every row knows its `part`, `chapter`, and `article_number`; amendment notes and editorial cross-references are routed to their own fields instead of being inlined into the article body.
- **Multi-script and a parallel slice** — native Uzbek-Latin, Uzbek-Cyrillic, and Russian, plus an aligned uz/ru parallel config.
- **Quality flags** that are shipped, not silently dropped, so consumers filter to their own bar.
- **A documented, reproducible sourcing methodology** (below) and a **clear license with a takedown contact**.

If you need maximum raw coverage today, one of the larger scrapes above may suit you better. If you need clean, structured, documented, license-clear text, that is what this is for.

---

## Sourcing & compliance

Responsible sourcing was treated as a first-class requirement, not an afterthought. The sourcing gate ran before any crawling, and its result is reproduced by `sourcing_check.py` (output saved to `data/sourcing_report.json`).

**robots.txt.** `https://lex.uz/robots.txt` is:

```
User-agent: *
Crawl-delay: 20
```

No `Disallow` entries — nothing is forbidden — and a 20-second crawl delay. v1 honored this strictly:

- single-threaded, one request at a time;
- at least 20 seconds between requests;
- a descriptive `User-Agent` that identifies the crawler and carries a contact address (`uzbek-legal-corpus-crawler/1.0 (+sukhrobnurali@gmail.com; portfolio research dataset)`);
- every page gzip-cached to disk, so the crawl is resumable and the server is **never re-fetched** for a page already held;
- exponential backoff on transient errors.

**Terms of use.** The `/agreement` page on Lex.uz is, in practice, a privacy policy — it concerns the handling of personal data. It imposes **no** restriction on automated access to, or reuse of, the legislative texts themselves.

**Copyright.** Legislative texts are **not copyrightable** under Uzbek law. Article 8 ("non-protected materials") of the Law on Copyright and Related Rights (LRU-42/2006) excludes official documents — laws, regulations, decisions — and their official translations from copyright protection. Consistent with this, Wikimedia Commons treats Uzbek legal texts as public-domain-exempt under the `PD-UZ-exempt` tag.

**Open data checked.** The national open-data portal `data.egov.uz` publishes legislation **registries and metadata** under CC BY-SA 4.0, but **not** the full normative text. The full text of the acts lives only on lex.uz, which is why lex.uz is the source here.

---

## Dataset structure

The dataset has **three configurations**. `articles` is the default.

### `articles` (default) — one row per article × language/script

The natural unit for retrieval and training. Document-level metadata is denormalized onto every article row so a single row is self-describing.

| Column | Type | Description |
|---|---|---|
| `id` | string | Row id, `{doc_id}-a{article_number}` (or `{doc_id}-full` for an unstructured act). |
| `act_group_id` | string | Groups the sibling-language versions of **one act** (see below). |
| `doc_id` | int | Lex.uz document id for this specific language/script version. |
| `doc_title` | string | Title of the act. |
| `doc_type` | string | `code`, `constitution`, etc. |
| `doc_number` | string | Official act number, where available. |
| `doc_date` | string | Adoption date. |
| `version_date` | string | The pinned consolidated date — the `ONDATE` at which this text was current (see Limitations). |
| `status` | string | In-force / amended / repealed, best-effort. |
| `part` | string | Part / section heading (`BOʻLIM` / `РАЗДЕЛ`), if any. |
| `chapter` | string | Chapter heading (`-bob` / `боб` / `глава`), if any. |
| `article_number` | string | Article number, e.g. `12` or `12-1`. |
| `article_title` | string | Article heading text. |
| `article_text` | string | The article body, cleaned. |
| `amendment_note` | string | Editorial amendment annotations for the article, routed to its own field. |
| `cross_references` | string | Editorial cross-reference / comment annotations, routed to their own field. |
| `language` | string | `uz` or `ru`. |
| `script` | string | `latin` or `cyrillic`. |
| `okoz_codes` | list[string] | OKOZ classifier codes (reliable). |
| `tsz_codes` | list[string] | TSZ classifier codes (best-effort, known-incomplete — see Limitations). |
| `source_url` | string | `https://lex.uz/{uz\|ru}/docs/{doc_id}`. |
| `n_tokens` | int | Whitespace token count of `article_text`. |
| `quality_flag` | string | `""` = clean; otherwise `empty`, `too-short`, `parse-uncertain`, or `no-articles` (see below). |

### `documents` — one row per act × language

The same acts, grouped to whole-document granularity for users who want full context rather than isolated articles. Columns: `doc_id`, `act_group_id`, `doc_title`, `doc_type`, `language`, `script`, `version_date`, `article_count`, and `full_text` (the articles concatenated in order).

### `parallel_uz_ru` — aligned uz-Latin ↔ Russian article pairs

Articles aligned by article number within an act. Columns: `act_group_id`, `article_number`, `doc_title`, `text_uz` (Uzbek Latin), `text_ru` (Russian). Useful for translation, cross-lingual retrieval, and alignment work.

### The hierarchy, and `act_group_id`

Legal text is a tree, and the schema keeps it:

```
document (act)
└── part        (BOʻLIM / РАЗДЕЛ)
    └── chapter (-bob / боб / глава)
        └── article  ← one row in the `articles` config
```

`part` and `chapter` are carried forward as context onto each article, so every article row records the part and chapter it sits under.

A single act exists as up to three sibling documents (uz-Latin, uz-Cyrillic, ru), each with its **own** Lex.uz `doc_id`. `act_group_id` is the stable key that ties those siblings together: filter on it to get all language/script versions of one law, or to join the `articles`, `documents`, and `parallel_uz_ru` configs.

---

## Languages & scripts

All three versions are **fetched directly from lex.uz** — there is **no synthetic transliteration** anywhere in this dataset:

- **Uzbek (Latin)** and **Uzbek (Cyrillic)** are published by lex.uz as separate documents. Their ids are related by negation: the uz-Latin document id is the negation of the uz-Cyrillic id.
- **Russian** is an independent document with its own id, resolved from each act's on-page language switcher during enumeration.

Text is Unicode **NFC**-normalized. The Uzbek modifier letters `Oʻ` / `gʻ` and the apostrophe `ʼ` (U+02BB / U+02BC) are **preserved** as-is — they are not folded to ASCII `'` or `o`/`g`, because that fold is lossy for Uzbek orthography.

---

## How it was built

The pipeline is a sequence of small, resumable stages. Each stage logs drop counts so the funnel is auditable end to end.

1. **`sourcing_check`** — fetch and evaluate `robots.txt`; record the terms/copyright findings. The gate must pass before anything is crawled.
2. **`enumerate_acts`** — from a seed list of the codes + Constitution (`codes_seed.json`), resolve each act's three sibling document ids and metadata into a manifest.
3. **`scrape`** — fetch each version with `httpx`, single-threaded, ≥20 s apart, and gzip-cache it to `data/raw_html/`. Resumable; cached pages are never re-fetched.
4. **`parse`** — with `selectolax`, split each document on its article-heading CSS class, carry part/chapter context down onto each article, and route amendment notes and editorial cross-references into their own fields. The UI button-bar chrome is stripped before any text is read.
5. **`clean`** — NFC-normalize and collapse whitespace; run **exact + MinHash near-duplicate** dedup **within each language/script slice** (so cross-language parallels are intentionally kept); assign quality flags.
6. **`build_dataset`** — assemble the three configs and (optionally) `push_to_hub`.

A funnel report is produced over these stages.

### Quality flags

`quality_flag` is **shipped, not hard-cut**, so consumers filter to their own bar rather than inheriting ours:

| Flag | Meaning |
|---|---|
| `""` | Clean. |
| `empty` | Empty article body after cleaning. |
| `too-short` | Below the minimum token threshold. |
| `parse-uncertain` | Structure extracted with low confidence. |
| `no-articles` | The act did not split into articles; stored as flat text. |

### Corpus statistics

Built from the full curated crawl of the 21 acts (20 codes + the Constitution). Every act was available in all three language/script versions.

**Pipeline funnel:**

| Stage | Count |
|---|---|
| Acts enumerated | 21 |
| Language/script versions targeted & fetched | 63 |
| Versions missing from cache | 0 |
| Article rows parsed | 21,653 |
| Dropped — exact + near duplicates (within language/script slice) | 632 (2.9%) |
| **Final `articles` rows** | **21,021** |

**Configs:** `articles` 21,021 rows · `documents` 63 rows · `parallel_uz_ru` 6,922 aligned pairs.

**Per language/script** (`articles`):

| Language | Script | Rows |
|---|---|---|
| Uzbek | Latin | 7,021 |
| Uzbek | Cyrillic | 7,022 |
| Russian | Cyrillic | 6,978 |

**Quality flags** (`articles`): clean 21,013 (99.96%) · `too-short` 7 · `parse-uncertain` 1 · `empty` 0 · `no-articles` 0.

**Volume:** 2,590,899 article tokens (whitespace count); mean 123 tokens/article; max 6,077.

**Per act** (article count, Uzbek-Latin version):

| Act | Articles | | Act | Articles |
|---|---|---|---|---|
| Civil Code (Part 2) | 811 | | Penal Enforcement Code | 199 |
| Criminal Procedure Code | 754 | | Budget Code | 179 |
| Code of Administrative Responsibility | 649 | | Administrative Court Procedure Code | 178 |
| Labor Code | 581 | | Water Code | 163 |
| Civil Procedure Code | 494 | | Constitution | 155 |
| Tax Code | 494 | | Housing Code | 141 |
| Customs Code | 415 | | Air Code | 136 |
| Criminal Code | 394 | | Election Code | 115 |
| Civil Code (Part 1) | 386 | | Land Code | 109 |
| Economic Procedural Code | 364 | | Town-Planning Code | 84 |
| Family Code | 220 | | | |

Russian article counts differ slightly where the official translation segments articles differently; the `parallel_uz_ru` slice aligns the 6,922 articles present in both Uzbek-Latin and Russian.

---

## Licensing & takedown

- **Code, pipeline, schema, and annotations** (the structuring, the quality flags, the cross-reference/amendment routing, the parallel alignment): **Apache-2.0**.
- **The legislative text itself**: public-domain-exempt under Article 8 of the Law on Copyright and Related Rights (LRU-42/2006), reproduced here with attribution to **lex.uz** as the source.

This dataset reuses the **legal text**. It does not redistribute lex.uz branding or wholesale-copy lex.uz's proprietary editorial/compilation layer; the on-page editorial annotations that are kept (amendment notes, cross-references) are isolated in their own fields and attributed.

**Takedown / corrections:** `sukhrobnurali@gmail.com`. If you are a rights holder or the source maintainer and want something changed or removed, contact me and I will act on it.

---

## Limitations

- **Pinned snapshot, not a live or amendment-history view.** Each act is captured at a single consolidated `version_date` (`ONDATE`). The dataset does not track amendment history and is not updated as the law changes. Always check lex.uz for the current text.
- **`status` is best-effort.** The in-force / amended / repealed value is extracted heuristically and may be stale or wrong for a given row.
- **`tsz_codes` are known-incomplete.** The TSZ classifier embeds its code together with a label in nested page elements, so extraction is partial. **OKOZ codes are reliable.**
- **Coverage is the curated codes + the Constitution**, not the full ~54k-act corpus on lex.uz. The full single-language corpus is planned as a future expansion ("session 2").
- **Parse coverage is imperfect.** Malformed or unusually structured documents may be dropped or land with a `parse-uncertain` / `no-articles` flag; drops are reported in the funnel.
- **Not legal advice, not authoritative.** See the disclaimer at the top.

---

## Intended uses

- Information retrieval and RAG over Uzbek legislation (article-level units with document context).
- Fine-tuning and instruction-tuning of Uzbek/Russian legal-assistant models.
- Fill-mask / continued pretraining on legal-domain Uzbek text in both scripts.
- Cross-lingual and translation work via the `parallel_uz_ru` slice.
- Legal-NLP research: classification by OKOZ code, citation/cross-reference extraction, script-transfer studies.

### Out-of-scope uses

- **Any use as authoritative legal text or as a substitute for legal advice.** Verify against lex.uz.
- Determining the *current in-force* status of a provision — this is a pinned snapshot.
- Building systems that present generated output as official legal guidance without a qualified human in the loop.

---

## Roadmap & related datasets

This corpus is part of a reusable structured-data pipeline for Uzbek NLP:

- `uzbek-islamic-qa` — community Q&A (done).
- **`uzbek-legal-corpus`** — this dataset.
- `uzbek-news` — free-category news for classification and summarization (planned).

Planned for this corpus specifically: the **full single-language corpus expansion** beyond the codes + Constitution toward the broader lex.uz act set.

---

*Source: [lex.uz](https://lex.uz) — National Database of Legislation of Uzbekistan. Contact: `sukhrobnurali@gmail.com`.*
