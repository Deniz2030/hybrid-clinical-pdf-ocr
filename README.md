> **Research companion v1.0.4 · Manuscript V6.5**

# Recovering image-embedded header fields from hybrid clinical PDF reports

Research materials for the manuscript *Recovering Image-Embedded Header Fields from Hybrid Clinical PDF Reports: A Controlled Comparison of OCR Engines, Hybrid Pipelines and Document Conversion on Synthetic Monitor Reports*, by Coşkun Deniz, Bayram Kose and Mohamed Kurdi.

The benchmark contains 50 synthetic Turkish monitor reports. H01–H10 were used for setting selection, with H01–H05 used for Docling. H11–H50 form the test set. The eight primary CPU routes each have three archived executions per test report. The selection reports and test reports share the same generator, layouts and fonts.

| Material | Directory |
| --- | --- |
| Current Tables 1–4 and Online Resource 1 | `revision_v63/tables/`, `revision_v63/Online_Resource_1.pdf` |
| Original table and supplementary CSVs used in replay | `tables/` |
| Current Figures 1–5, plotting data and scripts | `revision_v63/figures/` |
| Original figure inputs used in replay (prepared paths resolved by the evidence index) | `figures/` |
| Generator, extraction, field scoring and diagnostic rules | `code/hybrid/` |
| Replay analyses, region/full-page/Docling setting searches and primary inference driver | `analysis/`, `protocols/` and `validation/CPU_VERIFICATION/` |
| Original benchmark PDFs, annotations, degradation inputs, saved predictions, execution inventories and historical comparisons | `archives/`, expanded with the command below |
| Mapping from each distributed research file to its prepared path, size and SHA-256 | `EVIDENCE_INDEX.csv` |

## Reproduce the results

Use Python 3.11 or newer. The verification and preparation commands use the standard library. The saved-output replay was tested with CPython 3.12.14 on Linux using the versions in `requirements.txt`.

```bash
python -B reproduce.py verify
python -m pip install -r requirements.txt
python -B reproduce.py replay --output ../ocr-replay-results
```

Choose a new or empty output directory. The replay recalculates the archived primary results from archived words, positions, converter exports and annotations, regenerates the original five figures and checks the degraded inputs. It produces an execution summary, regenerated figures, numerical checks and historical comparison files. Full replay may take substantially longer on some machines. Numerical and image checks report discrepancies explicitly. The distribution preserves the original Windows timings. A fresh OCR execution on another host would measure different times.

To access the 50 benchmark PDFs or work with individual study files, expand all archives into a new directory.

```bash
python -B reproduce.py prepare --destination ../ocr-study
```

The original PDFs and annotations are then in `../ocr-study/data/hybrid_reports/reports/`. Code, inputs and records occupy the paths in `EVIDENCE_INDEX.csv`. Primary neural inference requires separately acquired model files and the compatible OCR environments. See [Experimental protocol and access](docs/PROTOCOL.md).

## Reading the results

On the 40 test reports, tuned Docling and RapidOCR 3 recovered means of 13.350 and 13.275 exact fields out of 15. The paired difference of 0.075 fields had a 95% report-bootstrap interval of −0.350 to 0.500. The mixed-field endpoint uses reference values for 80 unlabelled instances. Among the 520 instances with printed labels, RapidOCR 3 recovered 458 and Docling recovered 454. The table-cell endpoint assumes known source boundaries. Both hybrid routes preserved all 25,600 digital cells.

The field-validation rules were examined retrospectively. The first whitelist run and its repeat gave different results. The report-level test set supports conclusions about this synthetic report family. These data have no clinical deployment validation.

Citation metadata are in `CITATION.cff`.

## Licence

The authors' code, data, benchmark, figures, tables, records and documentation are released under the [MIT licence](LICENSE). Third-party fonts, model documentation and model files keep their own terms; see [RIGHTS.md](RIGHTS.md).

## V6.5-aligned materials

See [revision_v63/README.md](revision_v63/README.md) for the current tables, five updated figures, revised Online Resource 1, exact bibliography, and separate independent Linux Turkish Tesseract control. All nine original evidence archives and indexed prepared-file contents are unchanged. Redundant figure PDF/PNG exports were removed; editable SVGs and verified TIFFs remain. Two identical SVG copies are now mapped to the retained files in the evidence index. The earlier full-page PSM 11/direct-TSV comparator and PSM 6/pytesseract route both recovered 469/600 mixed header fields but preserved 25,599 and 161 cells respectively; the configuration comparison does not isolate the adapter or PSM. No fresh neural OCR reproduction is claimed.
