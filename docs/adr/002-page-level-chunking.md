# ADR-002: One chunk per PDF page

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

Every answer cites a document and a page, and a reader must be able to open that page in a PDF
viewer and find the quoted text. The corpus is six Tamil Nadu policy notes (2026-27): 1,114 PDF
pages, of which 1,051 have usable text.

Measured before choosing a chunk size:

- Pages are small booklet pages: median 103 words, 90% between 73 and 128 words, 4 pages above
  250 words (the largest, a table, has 1,020).
- Each PDF page also carries the previous page's text outside the visible page box. Read naively,
  two pages are woven together line by line (1,025 of 1,114 pages affected).
- 7 pages print headings twice with a small offset ("AAnnnniimm"), and some annexure pages are
  images with no text layer.

## Decision

- A chunk is one PDF page. Pages over 250 words are split into 250-word pieces with a 50-word
  overlap, and every piece keeps the page number. Result: 1,058 chunks.
- Text is read only from inside the visible page box (`page.within_bbox(page.bbox)`), with exact
  duplicate characters removed.
- Pages with under 100 characters, or with more than 8% doubled letters, are skipped and logged.
- Citations use the PDF page number (what a viewer shows), not the printed page number, which is
  about 3 lower and sometimes missing.

## Alternatives considered

- **Fixed-size chunks across pages (~400 tokens).** Would almost never apply here (pages are
  ~140 tokens), and a chunk spanning two pages has no single page to cite.
- **Repairing the doubled-letter pages.** Seven pages (0.6% of the corpus); skipping them keeps
  the parser simple.

## Consequences

- Every citation maps to exactly one page, so quotes can be checked automatically (ADR-003).
- A sentence or list that runs over a page break is cut in two. Real example, dev038: the
  marriage-assistance schemes are listed from p.27, and the amounts follow the last scheme on
  p.28. The model, seeing both pages as separate sources, read the amounts as belonging only to
  that last scheme.
- The 7 skipped pages and the image-only annexures cannot be cited. They are listed in the build
  log and in the README's known limitations.

## Revisit when

- Retrieval misses traced to page breaks become frequent. The cheapest fix is to send the
  neighbouring page along with each retrieved page, without changing what is cited.
- Documents with full-size pages (several hundred words each) are added.
