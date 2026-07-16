# AAAI-27 official author kit provenance

## Verdict

This directory contains the exact AAAI-27 author kit downloaded from the
AAAI website, not a renamed AAAI-26 template. The authoritative files for the
anonymous manuscript are:

- `AuthorKit27/AnonymousSubmission2027.tex`
- `AuthorKit27/aaai2027.sty`
- `AuthorKit27/aaai2027.bst`
- `AuthorKit27/ReproducibilityChecklist.tex`

`CameraReady2027.tex` is retained as the camera-ready instruction/example
source. The official ZIP and every extracted file are covered by
`SHA256SUMS`.

## Acquisition record

- Retrieval time: 2026-07-16 (Asia/Shanghai)
- Conference landing page:
  https://aaai.org/conference/aaai/aaai-27/
- Author-kit link exposed by the official conference page:
  https://aaai.org/authorkit27/
- Resolved official ZIP:
  https://aaai.org/wp-content/uploads/2026/05/AuthorKit27.zip
- HTTP content type: `application/zip`
- HTTP content length: `5,495,535` bytes
- HTTP `Last-Modified`: `Thu, 28 May 2026 15:54:36 GMT`
- ZIP SHA-256:
  `e28c6ac9bc6eb3b4e2d849547d2cefb5162610ee39d0a12e0dc62d1126b44a7d`

The friendly `/authorkit27/` endpoint returned HTTP 403 to a command-line
client, while the official WordPress ZIP linked behind it returned HTTP 200.
The ZIP is therefore the primary source used here.

## Independent mirror check

The Coauthor AAAI-27 template page was inspected only as a fallback/index:

https://coauthor.thesify.ai/templates/aaai-2027-latex-template

Its server-rendered Nuxt payload identifies source-file IDs for
`aaai2027.sty`, `aaai2027.bst`, `ReproducibilityChecklist.tex`, and
`CameraReady2027.tex`. It also embeds `main.tex`. That embedded `main.tex` is
byte-for-byte identical to the official
`AnonymousSubmission2027.tex`:

`035ebdb17e57885a1fd43a188fd17777bdbf90f1fda1a1e000c49c7f52ce1f9d`

No Coauthor-hosted file replaces the AAAI-hosted ZIP in this directory.

## Submission requirements checked on 2026-07-16

Official submission instructions:

https://aaai.org/conference/aaai/aaai-27/submission-instructions/

The current AAAI-27 requirements relevant to this repository are:

- Use the official AAAI two-column style on US Letter paper.
- Use anonymous double-blind submission mode.
- Limit technical content to seven pages; later pages may contain only
  references and the reproducibility checklist.
- Omit acknowledgements from the review submission.
- Use embedded Type 1 or TrueType fonts; Type 3 fonts are forbidden.
- Complete the official reproducibility checklist and upload it separately.
- Provide code, data, and other materials needed for reproducibility at
  submission time. A promise to release them later is not evidence of
  reproducibility.

The kit itself adds several hard constraints that directly affect the current
draft:

- Load `\usepackage[submission]{aaai2027}`.
- Do not load `geometry`, `hyperref`, `navigator`, `times`, or other
  layout/font replacements.
- Keep `/TemplateVersion (2027.1)` in the PDF metadata.
- Use `aaai2027.bst`; the style selects it automatically.
- Keep all fonts embedded, including fonts inside figures.

## Local compilation verification

The stock `AnonymousSubmission2027.tex` initially exposed four missing TeX
dependency groups. They were installed system-wide from Ubuntu packages:

- `texlive-fonts-extra` (`newtxtext.sty`)
- `texlive-plain-generic` (`binhex.tex`)
- `texlive-science` (`algorithm.sty` and `algorithmic.sty`)
- `fonts-texgyre` and `tex-gyre` (TeX Gyre Termes metrics/outlines)

The verification command is:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
pdffonts AnonymousSubmission2027.pdf
pdfinfo AnonymousSubmission2027.pdf
```

The compile is intentionally performed in a temporary directory so the
official source tree and recorded hashes stay unchanged.

Fresh verification after dependency installation:

- stock anonymous example: compiled, 10 pages, US Letter
- stock checklist: compiled standalone, 2 pages, US Letter
- anonymous-example fonts: eight embedded Type 1 fonts, zero Type 3 fonts
- extracted official files still match `SHA256SUMS`

The stock instruction example itself has a small overfull box and the blank
checklist has underfull boxes; these warnings are in the vendor examples and do
not change the source hashes.

## Current-draft migration smoke test

A temporary, non-repository copy of `paper/aaai2027/main.tex` was mechanically
migrated to the official preamble, with `geometry`, `hyperref`, and the manual
plain bibliography style removed. This smoke test is not the final manuscript
edit.

Results:

- compilation succeeded with `aaai2027.sty` and `aaai2027.bst`
- six total pages, US Letter
- anonymous title block rendered as `Anonymous submission`
- no author name or affiliation leakage found by PDF text search
- all citations and cross-references resolved in the final LaTeX pass
- zero Type 3 fonts

One remaining format blocker was found in the current Figure 1 PDF. It embeds
three DejaVu Sans fonts as `CID TrueType / Identity-H`. The 2027 instructions
explicitly reject CID/Identity-H fonts, including fonts inside figures. The
figure must be re-exported with text converted to outlines or with an
AAAI-compatible Type 1 workflow; simply setting Matplotlib `pdf.fonttype=42`
does not solve this.

No completed project-specific reproducibility checklist exists yet. The stock
blank checklist compiles, but a filled copy still has to be produced and
uploaded separately from the main paper.

## Integrity check

Run from this directory:

```bash
sha256sum -c SHA256SUMS
```
