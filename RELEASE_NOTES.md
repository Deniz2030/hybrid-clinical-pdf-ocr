# Release v1.0.4 — line-ending repair and open licensing

This release is aligned with manuscript V6.5. No scientific content, result, table or figure is changed.

## Checksum repair

During the first GitHub upload, automatic line-ending conversion (CRLF to LF) changed the bytes, and therefore the SHA-256 checksums, of 32 CSV and JSON files listed in `REPOSITORY_MANIFEST.csv`. Their scientific content was unchanged. The original CRLF bytes have been restored and now match the recorded checksums. A `.gitattributes` file (`* -text`) disables line-ending conversion so the files are stored byte-for-byte. `python -B reproduce.py verify` passes for all distributed files, prepared study files and archive members.

## Licensing

The MIT licence added when the GitHub repository was created conflicted with the copyright-reserved statement in `RIGHTS.md`. The authors have agreed to make the research materials openly available under the MIT licence. It covers the authors' original code, data, benchmark, figures, tables, records and documentation. Third-party fonts, model documentation and model files keep their own terms (`RIGHTS.md`).

`LICENSE`, `RIGHTS.md`, `README.md`, `CITATION.cff` and `REPOSITORY_MANIFEST.csv` were updated accordingly. The manuscript should identify release v1.0.4 and its public URL.

---

# Release v1.0.3 — public companion cleanup

*Historical entry. Its licensing statement is superseded by release v1.0.4 (MIT).*

This release is aligned with manuscript V6.5. The repository is prepared for public distribution, subject to rights-holder authorization; no new reuse licence is granted.

## Removed redundant files

- `revision_v63/figures/Fig1.pdf` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig1.png` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig2.pdf` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig2.png` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig3_fresh_selection.pdf` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig3_fresh_selection.png` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig4_fresh_fields.pdf` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig4_fresh_fields.png` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig5_fresh_supplementary.pdf` — Redundant artwork export; editable SVG and verified TIFF retained.
- `revision_v63/figures/Fig5_fresh_supplementary.png` — Redundant artwork export; editable SVG and verified TIFF retained.
- `figures/Fig1.svg` — Byte-identical to revision_v63/figures/Fig1.svg; prepared path preserved by evidence index.
- `figures/Fig2.svg` — Byte-identical to revision_v63/figures/Fig2.svg; prepared path preserved by evidence index.

## Renamed without changing content

- `revision_v63/Bibliography_V6_3_1.txt` → `revision_v63/Bibliography_V6_5.txt`
- `revision_v63/tables/Table_1_V6_3_1.csv` → `revision_v63/tables/Table_1_V6_5.csv`
- `revision_v63/tables/Table_2_V6_3_1.csv` → `revision_v63/tables/Table_2_V6_5.csv`
- `revision_v63/tables/Table_3_V6_3_1.csv` → `revision_v63/tables/Table_3_V6_5.csv`
- `revision_v63/tables/Table_4_V6_3_1.csv` → `revision_v63/tables/Table_4_V6_5.csv`

## Preserved evidence

All nine original ZIP evidence archives remain byte-for-byte identical. All prepared evidence paths and their content hashes are preserved. Four main tables and 42 numbered references match V6.5 after whitespace normalization. All five retained TIFFs match embedded manuscript RGB pixels. Historical scripts, raw predictions, controls, environment records, source notices and supplementary material are retained. No fresh OCR inference or new scientific validation is claimed.

The original upload is unchanged. The manuscript must identify release v1.0.3 and its actual public URL before journal submission.
