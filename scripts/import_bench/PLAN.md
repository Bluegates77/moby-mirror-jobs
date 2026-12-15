# Import bake-off (plan, 2026-12-15)

**Goal (owner's order).** Many public tools are given the same public files and the same tasks; we score each; the overall best is the base; for every task it misses, the best tool at that task shows what to add; the result is OUR code (shipped with the site, runs on the person's device). The bake-off is run by us on GitHub, never by a user.

**Rules.** (1) Only tools whose licence lets us run and benchmark them. (2) We never copy code of a copyleft or unclear-licence tool into the site: we take what it teaches (the idea, the result, the failing case) and write our own, or take a permissive equal. (3) Only public-domain or openly licensed files in the corpus, each with its source and licence recorded in a manifest. (4) Nothing a person gives us is ever used for this.

## Candidates (licence read from each repository's own LICENSE file on 2026-12-15; stars to be filled by the workflow, not guessed)
| Tool | What it does | Licence (verified from its LICENSE) | Can we benchmark it? | Can we copy code into the site? |
|---|---|---|---|---|
| pdf.js (Mozilla) | PDF text, fonts, images; already in the site | Apache-2.0 | yes | yes (already vendored) |
| Docling | PDF/Office/HTML/images to structured document, tables, layout | MIT | yes | yes (Python, so ideas and models only) |
| pdfplumber | PDF words, lines, tables by geometry | MIT | yes | ideas (Python) |
| pdfminer.six | PDF layout analysis | MIT | yes | ideas (Python) |
| pypdf | PDF text and metadata | BSD-style | yes | ideas |
| Unstructured | many file types to elements | Apache-2.0 | yes | ideas |
| Marker | PDF/images/Office to Markdown | Apache-2.0 code; model weights carry their own terms (read before use) | yes | code ideas only |
| MinerU | PDF to Markdown/JSON | its own licence, Apache-2.0 plus extra terms (read before use) | yes, if terms allow | no, until terms are read |
| Surya | OCR, layout, tables | Apache-2.0 code; weights carry their own terms | yes | ideas |
| PaddleOCR | OCR, layout, tables (PP-OCR already in the site) | Apache-2.0 | yes | yes (models already vendored) |
| RapidOCR | ONNX OCR | Apache-2.0 | yes | yes |
| RapidAI TableStructureRec | table structure, ONNX | Apache-2.0 | yes | yes |
| Table Transformer (Microsoft) | table detection and structure | MIT | yes | models and ideas |
| LayoutParser | layout detection | Apache-2.0 | yes | ideas |
| Tesseract | OCR | Apache-2.0 | yes | yes |
| olmOCR (AI2) | page to text with a vision model | Apache-2.0 (large model, too heavy for the page) | yes | no (too heavy) |
| GROBID | scientific papers to structure | Apache-2.0 (Java) | yes | no |
| Apache Tika | any file to text and metadata | Apache-2.0 (Java) | yes | no |
| opendataloader-pdf | PDF to structured data | Apache-2.0 | yes | ideas |
| MarkItDown (Microsoft) | Office/PDF/HTML to Markdown | MIT | yes | ideas |
| mammoth.js | Word to HTML | BSD-2-Clause | yes | yes (small, JS) |
| SheetJS | spreadsheets | Apache-2.0 (community edition) | yes | yes (already vendored as xlsx-js-style) |
| python-docx / python-pptx | Word / PowerPoint | MIT | yes | ideas |
| PyMuPDF | fast PDF reader | AGPL-3.0 (or paid) | benchmark only | NO, never |
| Pandoc | document converter | GPL-2.0-or-later | benchmark only | NO, never |

Not scored (closed or paid): Greenhouse, Ashby and other hosted parsers; they only serve as a look at what the finished import should feel like.

## The corpus (target 3,000 files, built by a script, every file in `manifest.json` with source and licence)
PDF with text; PDF scans; photos of documents (tilted, dim, shadowed); Word; Excel; PowerPoint; HTML; Markdown; CSV/TSV; plain text; EPUB; RTF; ODT/ODS/ODP; images with charts; forms; invoices and receipts; resumes and CVs; papers (two columns); slides; menus and timetables; legal and government documents; non-English and mixed-script text. Public sources only (public-domain government and archive documents, openly licensed datasets, our own generated documents where the generator records exactly what it drew). A set is held out and never used for tuning.

## The tasks (what is scored, per element; each one has an exact expected answer)
- **Text structure:** headings and their levels; paragraphs (one paragraph is one block, not merged with the next); bullets and numbered lists (nested, wrapped, with and without a marker in the text); reading order; two and three columns; headers, footers, page numbers; footnotes.
- **Rows:** title left, dates right (CV rows); label: value fields; key-value pairs side by side.
- **Tables:** found, cells right, header row, merged cells, tables without borders, tables across pages.
- **Typed parts:** every date form (ISO, US, UK, written, month-year, ranges, "Present", two-digit years, other languages, time zones), times (12 and 24 hour, with and without a date), durations, money in many currencies, percentages, units, phone numbers by country, e-mails, links, handles, addresses, postcodes, ISBN, DOI, IDs; ambiguous dates must be flagged, never guessed silently.
- **Style:** bold, italic, underline, strike, size, colour, highlight, font family class (serif, sans, mono), alignment, indent.
- **Objects:** images (found, cropped right), charts (found, type, data when readable), formulas, code blocks, links with their targets, footnote links, form fields and check boxes.
- **Robustness:** rotated, skewed, noisy, low-resolution, faded, handwriting flagged; password-protected and damaged files fail cleanly; very large files; empty files; hostile files (zip bombs, huge images, malformed XML) are refused safely; time and memory per page.
- **Round trip:** every found date, number and link edited in the native version and read back unchanged; the native version re-exported.

## How it runs (GitHub, owner's order: all shards, on the public repository, never on a user's device)
A workflow with 20 shards; each shard takes every 20th file of the manifest, runs each tool in its own container, writes one JSON result per tool and file; a final job merges them into the score table (tool by task) and a list of every case any tool got wrong. Results are kept as artifacts. Tools that cannot run on a runner (too heavy, paid) are listed as not run, with the reason.

## Building the winner
1. The tool with the highest overall score is the base to learn from.
2. For each task it misses, the best tool at that task is studied, and we write our own rule or model step for it (licence rules above).
3. Our importer (`doclayout.js`, `entities.js`, the readers) is tuned against the corpus until the score stops improving on the held-out set. It is the only thing shipped; the tools are never shipped.
4. The same scoring is added to our own tests as a smaller permanent set.

## Open decisions and facts
- **The repository `Moby-Dick-` is PRIVATE today** (checked 2026-12-15), so Actions minutes cost money. A public repository gives free minutes. Recommended: a separate new public repository that holds only the bake-off (harness, manifest, results), so the site's code stays private. Needs the owner's go-ahead; nothing was created.
- Stars: to be read by the workflow from the repository pages; none are quoted here from memory.
- Model weights of Marker, Surya and MinerU carry terms of their own: read them before any run that downloads them.
- Status: plan and candidate list only; the harness, the corpus script and the workflow are not built yet.

## Added 2026-12-15 (owner): what "like Lever or Greenhouse, but better" means
Their import reads a file, fills typed fields (name, dates, employers, schools) and shows them next to the original. Ours must go further and must not depend on how the page is arranged.

**Recognition that ignores arrangement.** A field is found by what it IS (a date, an amount, a name, a heading, a table, a link, an address), never by where it sits. Scored tasks added to the bake-off, each on the same content laid out many ways: single, two and three columns; sidebar layouts; dates on the left, right, above or under; label above, beside or below its value; tables with and without borders, merged cells, rotated headers; text boxes and callouts; headers and footers; stamps and watermarks; right-to-left; shuffled field order; the same document in 20 different templates must give the same typed result.

**Native model must hold what the source holds.** Today a note has paragraphs, lists, tables and styled runs only (no alignment, no columns, no free placement, no borders, no sizes beyond a few steps). To import "the exact file but editable" the note needs, as separate work: block alignment and indent; columns and side-by-side blocks; bordered boxes and rules; free-sized images and shapes with position; per-run font size and family class; page-like regions for slides and forms; every typed part (date, time, amount, link, checkbox) editable in place. Each addition gets its own tests, and old notes must still open.

**Order of work.** 1) bake-off tells us which extraction rules win; 2) the note model grows the pieces above; 3) our importer maps typed results onto them; 4) review sheet shows the original beside the editable version with each found field highlighted and a confidence, as in the owner's reference video.
