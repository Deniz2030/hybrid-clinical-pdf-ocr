# Companion v1.0.3 — V6.5 alignment

The parent archive remains the source of canonical inputs and historical outputs. Do not replace them with this release layer. The historical directory name is retained for compatibility. The four main tables and 42 numbered references were compared with manuscript V6.5 and match after whitespace normalization. The manuscript and author portraits are outside the companion distribution.

- `tables/`: exact transcription of four main Word tables; historical comparison in the prose and `revision_v6/Alternative_Tesseract_Rescore.csv` remains distinct from Table 2.
- `figures/`: editable SVGs, manuscript-matching TIFFs, numerical inputs and plotting scripts. TIFF pixels match all five V6.5 manuscript figures. Alternative PDF and PNG exports are omitted to avoid redundancy. Historical replay uses the unchanged original prepared figure inputs; the evidence index maps two identical SVGs to the retained copies.
- `Online_Resource_1.pdf`: Tables S1–S3 with updated replay status; numerical entries unchanged.
- `Bibliography_V6_5.txt`: 42 numbered manuscript references for traceability; other references attributed in prose remain in the manuscript.
- `independent_tesseract_control/`: 40-report independent regional Turkish OCR control, not part of the primary Windows comparisons.
- `replay_checks/`: recorded historical and accelerated selection/supplementary archived-output checks. The accelerated wrapper uses RapidFuzz 3.14.3 and tests 1,000 random character and token pairs against the original edit-distance implementation before substitution. Run `python revision_v63/replay_checks/accelerated_replay.py ../ocr-study selection` (or `supplement`) after preparation and dependency installation, including RapidFuzz. The original unaccelerated replay remains available.

Reproducibility limitations: exact original neural-model fresh inference remains incomplete; the historical whitelist repeat did not apply its intended whitelist. See the root `RIGHTS.md` for attribution and reuse terms.
