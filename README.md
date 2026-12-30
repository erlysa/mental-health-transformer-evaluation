# Comparative Evaluation of BERT-Based Models for Mental Health Disorder Classification

This research repository documents a comparative evaluation of BERT, MentalBERT, MentalRoBERTa, and frozen/fine-tuned BERT hybrid architectures for seven-class mental health text classification. It contains the original experiment pipeline and the subsequent revision experiments.

## Experimental design

- Light text cleaning and deduplication, stratified 80/10/10 split, model-specific tokenization and head-tail truncation.
- Optuna hyperparameter search for six base models, using validation macro F1 as the objective.
- Comparison of fine-tuned transformers and frozen/fine-tuned BERT with CNN, BiLSTM and attention; initial evaluation covers 17 configurations.
- Additional baseline comparisons, multi-seed training (42, 123, 2024), BERT + CNN learning-rate sensitivity and paired masking analysis.
- Final reporting includes class-level metrics, statistical comparisons, calibration and inference measurements when available.

NB9 is a sensitivity analysis, not a new Optuna optimization. NB10 is an inference-stage paired masking experiment; its extended analysis is exploratory.

## Repository contents and execution order

| Stage | Notebook | Purpose | Required input | Result archive |
|---|---|---|---|---|
| NB1 | [nb1-preprocessing](notebook/nb1-preprocessing.ipynb) | Light text cleaning, deduplication, stratified splitting and token-length analysis | Original Kaggle dataset | [`output_nb1/`](results/output_nb1/) |
| NB1B | [nb1b-optuna](notebook/nb1b-optuna.ipynb) | Optuna tuning of six base models on validation macro F1 | NB1 | [`output_optuna/`](results/output_optuna/) |
| NB2 | [nb2-bert-mental](notebook/nb2-bert-mental.ipynb) | Fine-tuned BERT, MentalBERT and MentalRoBERTa | NB1, NB1B | [`output_nb2/`](results/output_nb2/) |
| NB3 | [nb3-ablation-nonbert](notebook/nb3-ablation-nonbert.ipynb) | Frozen BERT with CNN, BiLSTM, Attention and combinations | NB1, NB1B | [`output_nb3/`](results/output_nb3/) |
| NB4 | [nb4-ablation-bert](notebook/nb4-ablation-bert.ipynb) | Fine-tuned BERT hybrids with CNN, BiLSTM and Attention | NB1, NB1B | [`output_nb4/`](results/output_nb4/) |
| NB5 | [nb5-summary](notebook/nb5-summary.ipynb) | Initial comparison, McNemar tests and class-level analysis | NB1, NB1B, NB2–NB4 | [`output_nb5/`](results/output_nb5/) |
| NB6 | [nb6-data-revision](notebook/nb6-data-revision.ipynb) | Audit of prior results, near-duplicate review and revision module generation | NB1, NB1B, NB2–NB4 | [`rev06/`](results/rev06/) |
| NB7 | [nb7-baseline](notebook/nb7-baseline.ipynb) | Frozen BERT + Linear and RoBERTa base baselines | NB1, NB6 | [`rev07/`](results/rev07/) |
| NB8 | [nb8-multi-seed](notebook/nb8-multi-seed.ipynb) | Additional training at seeds 123 and 2024; seed 42 retained from prior experiments | NB1, NB6 | [`rev08/`](results/rev08/) |
| NB9 | [nb9-hybrid-tuning](notebook/nb9-hybrid-tuning.ipynb) | BERT + CNN learning-rate sensitivity (0.5× and 1.5×) | NB1, NB6 | [`rev09/`](results/rev09/) |
| NB10 | [nb10-masking-experiment](notebook/nb10-masking-experiment.ipynb) | Paired masking inference and exploratory ADHD analysis | NB1, NB6, NB8 (seed-123 weights) | [`rev10/`](results/rev10/) |
| NB11 | [nb11-summary-revision](notebook/nb11-summary-revision.ipynb) | Final revision evaluation, sensitivity, calibration and summary | NB1, NB6–NB10, annotator files when available | [`rev11/`](results/rev11/) |

The [shared utility module](notebook/mh_utils.py) is required by NB1–NB5 (including NB1B). NB6 writes the five revision modules (`rev_base.py`, `rev_core.py`, `rev_audit.py`, `rev_train.py`, `rev_report.py`) into its private output folder; subsequent notebooks validate and import that version.

## Dataset and models

- Dataset: [Mental Health Disorder Detection Dataset](https://www.kaggle.com/datasets/nazmussakibrupol/mental-health-disorder-detection-dataset), using the `body` and `category` columns.
- Pretrained models: [BERT](https://huggingface.co/bert-base-uncased), [MentalBERT](https://huggingface.co/mental/mental-bert-base-uncased), [MentalRoBERTa](https://huggingface.co/mental/mental-roberta-base), and [RoBERTa base](https://huggingface.co/roberta-base).
- Request authorized access to gated models and store the Hugging Face token as `HF_TOKEN` in Kaggle Secrets. Never commit a token.

The dataset is not redistributed here. Consult its terms and obtain it from the original provider. This is research on text classification, not a clinical diagnostic tool.

## Reproduction on Kaggle

1. Create a private Kaggle notebook and import the relevant `.ipynb`. Attach the dataset for NB1 and make `mh_utils.py` available through a private Kaggle input for NB1–NB5.
2. Enable internet/model access as needed, add the secret, and use GPU acceleration for training and masking inference. NB5, NB6 and NB11's default economical mode can use CPU.
3. Run NB1, NB1B, NB2, NB3, NB4 and NB5; preserve the full original output of each run. For NB6, attach one version each of NB1, NB1B and NB2–NB4 outputs.
4. Run NB6 and review the audit privately. Attach the matching complete NB1 and NB6 outputs to NB7, NB8 and NB9. Run them in order.
5. Attach NB1, NB6 and NB8 to NB10, including the required seed-123 checkpoints. Preserve the latest complete `rev10` output.
6. For NB11 attach the same NB1 and NB6–NB10 outputs (one extracted version of each). Supply private annotator files `anotator_A.csv` and `anotator_B.csv` when available. Start with `MODE = 'hemat'` to use saved results without retraining.
7. Use the exact original output directory names when attaching Kaggle inputs. Do not substitute the public `results/` archive for the complete private artifacts.

If dependencies are missing, consult [requirements.txt](requirements.txt). It lists dependencies without invented version pins. Use the package and hardware metadata captured from the actual experimental runtime; for example, NB6 manifest includes `runtime_audit`, and revision training records runtime/hardware information.

## Results and data protection

The [results directory](results/) organizes publishable output by notebook. No actual result files were provided when this repository was prepared; the per-stage README files identify suggested artifacts. Add only verified, aggregate research outputs copied from the actual run. Raw posts, text arrays, test-level predictions/probabilities, manual annotation data, checkpoints, and private archives must remain private. Inspect workbooks, figures, JSON and CSV before publication. Do not disclose restricted model weights or dataset content.

For a full reproduction, keep a separate private backup of all Kaggle outputs, including manifests and checkpoints. The repository's public result folders are not intended to be used as notebook inputs.

## Environment and reporting

Record the Python/package versions, GPU model, and runtime from the actual sessions (not a guessed environment). See [environment template](docs/environment-template.md). The original code is preserved in notebook form, with only cell-format conversion and the utility filename normalized.

## Citation

If this work is used for research, cite the associated article or thesis once its final bibliographic details are available. Add the final DOI and article citation here after publication.

## License

No license has been assigned in this package. Verify ownership and any dataset/model restrictions before selecting a license or making the repository public.
