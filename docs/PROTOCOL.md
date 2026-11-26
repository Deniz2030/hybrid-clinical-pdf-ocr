# Experimental protocol and access

## Which records support each result?

| Manuscript location | Prepared files and interpretation |
| --- | --- |
| Section 3.1 and Figure 1 | `data/hybrid_reports/reports/` contains the 50 canonical two-page PDFs, 50 lossless headers and 50 annotations. `code/hybrid/make_reports.py` generates their content. Ten digital tables per report yield 640 scored cells. Both splits cover eight layout/font combinations. |
| Table 1 and Figure 3 | `evidence/supplement/fresh_evidence/extended/` contains the first selection outputs. `evidence/supplement/CPU_Revision/repeat_experiments/raw/` contains the repeats. The 48 regional Figure 3 values use the uniform direct-TSV grid with confidence threshold zero and both language files available. The other 16 values concern the Turkish full-page grid. The selected primary Tesseract routes use the pytesseract dictionary interface. |
| Table 2, Figure 4 and Table S3 | `validation/CPU_VERIFICATION/primary_predictions.zip` contains 960 report/run records and 240 accompanying Docling exports. `analysis/primary.py` checks the report scores, printed-label assignments, paired comparisons and all 90 field counts. The CPU driver checks every repeated payload and local elapsed time. |
| Figure 5 and Section 4.3 | The first and repeated ablation predictions, their 1,600 paired score rows, the plotting inputs and the 2,250 selection/ablation case comparisons are retained. The whitelist yielded 12.025 exact fields in the first pass and 11.750 in the repeat. The repeat did not apply the intended whitelist configuration. |
| Table 3 | `evidence/frozen_rule_outputs.json` records extracted fields, corrections and flags. `analysis/rules.py` recomputes the parser outputs for six routes and compares 3,600 field decisions against the 40 reports. Flagged fields are unresolved in the after column. |
| Table 4 | All three text exports per report and mode and the input/output hashes for each successful conversion are included. The recreated scoring compares 360 text exports with their receipts, then rescores the first of each identical triplet. The converted PDF binaries themselves are outside this repository. |
| Table S1 and Section 5 | `results/hybrid/` and `validation/held_out_ocr_replay/` contain earlier Windows results and a separate Linux replay. `validation/prospective_fixed_weight/` contains the separate 40-report fixed-weight control. These cohorts and their timing protocols differ from Table 2. |
| Table S2 and Section 5 | Includes two recorded passes for each of 200 secondary route/input combinations and 40 tuned-primary comparators. The four Docling degradations use H11–H20. Weight sensitivity compares three Turkish models twice on H11–H50. The earlier full-page PSM 11/direct-TSV cohort recovered 25,599 cells, versus 161 with PSM 6/pytesseract. Both recovered 469 header fields. |

Current primary and supplementary intervals use 20,000 report-level bootstrap samples. The original Windows intervals in Table S1 used 10,000 samples and different timing quartiles. The repository preserves the original denominators and settings. The 29-report historical no-table Docling run is identified in Table S1. Each inferential unit is a report. Same-host repetitions assess repeatability. For the labelled-only comparison, report-level proportions account for the differing number of printed labels across layouts.

## Generating reports and figures

The canonical PDFs are the inputs to all comparisons. The seed in the generator is `7000 + report number`. The 15 field values, table contents and annotated header images can be checked against the generator. Names, report identifiers and physiological sequences are synthetic. The blood type and the layout/font profile follow the same eight-report cycle, so the separate effects of those factors cannot be inferred from this benchmark.

The generator requires python-docx, Pillow, PyMuPDF, the named Liberation/DejaVu fonts and LibreOffice on PATH. From the prepared tree, use a new output folder.

```bash
python -B code/hybrid/make_reports.py ../new-synthetic-reports 50 10
python -B prepare_degraded.py --output ../new-degradations
```

On the separate replay host all 50 annotation objects and header pixel arrays regenerated exactly. All 32,000 cell contents were preserved. PDF bytes, page renderings and PDF-engine text ordering differed across LibreOffice environments. Use the distributed original PDFs whenever comparing OCR outputs. The degradation script validated 280 images by decoded RGB and grayscale hashes and retains the 40 source degraded PDFs. Recreating an equivalent PDF container can change its byte digest.

The figure scripts render data and diagrams programmatically. All five original manuscript PNGs were reproduced byte-for-byte in the tested environment. The V6.5 manuscript uses updated artwork in `revision_v63/figures/`; the five TIFFs match the current manuscript image pixels. Font or graphics-stack differences can affect PNG bytes or rasterized pixels elsewhere. The replay reports the image comparison alongside its numerical checks.

## Fresh inference

The replay uses local archived predictions and runs without external OCR models. To execute the current primary routes anew, prepare the tree and consult `validation/CPU_VERIFICATION/README.md`. Its `weights.csv` contains 17 expected hashes covering model/configuration files and the Tesseract binary/language files. Software inventories and model-source records are included. Use the original H-series PDFs and frozen selections. The exact current Windows executable, libraries and model checkpoints are external. The original historical Windows model has no recorded checksum. The package authorizes no third-party redistribution. The complete Windows neural and OCRmyPDF stacks were not rerun during release preparation.

The registered OCRmyPDF options for Table 4 were Turkish, PDF output, optimization level zero and two jobs. Each mode used one of `--skip-text`, `--redo-ocr` and `--force-ocr`. In a compatible OCRmyPDF installation an individual conversion takes this form.

```bash
ocrmypdf --redo-ocr -l tur --output-type pdf --optimize 0 -j 2 -q input.pdf output.pdf
```

The prepared `protocols/` directory contains the recorded selection and ablation inference drivers. Their `--help` lists inputs and output destinations. External engines, weights and staged, label-free PDFs are needed for fresh runs. Primary timing is the across-report median and interquartile range of the three-run mean on the Lenovo Windows CPU. The archive can reproduce the summary of the recorded durations.

## Execution history and data scope

An unsuccessful OCRmyPDF repeat encountered a missing Tesseract executable on PATH. The successful three-pass cohort is identified by per-report hashes and zero exit codes. In the first Docling selection pass, six EasyOCR-backed configurations each recorded two failed attempts per report before a successful retry. The timing records retain those 60 status entries. Only successful outputs enter selection calculations. The historical comparison and the corrected current statistics use distinct files.

Pilot documents D1/D2 and their extracted text, personal photographs, the manuscript and private work logs are outside the deposit. The current table data, the scope of the raw evidence and the exact replay commands are documented here so the repository can be cited independently of them.

The authors disclose the use of Claude in the initial implementation, analysis and editing, and ChatGPT and Codex in implementation, analysis, verification, programmatic figure preparation and manuscript revision. The substantive study results and their interpretation remain the authors’ responsibility.
