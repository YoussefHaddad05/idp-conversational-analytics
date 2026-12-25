# BiGRU-CRF leakage audit

## Decision

No evidence of direct target leakage, duplicate invoices across partitions, or training vocabulary contamination was found in the checks below. The saved checkpoint reproduced the reported inter-template score. Report the result as performance on FATURA2's supplied word tokens and reading order. It does not measure end-to-end OCR or performance on arbitrary invoices.

## Scope and provenance

- [FATURA2 snapshot](https://huggingface.co/datasets/mathieu1256/FATURA2-invoices/tree/bcbb2fbb3c4701b87f5659ecbfbc55ad695aac21) and the repository's [inter-template split](../data/splits/splits_inter.json).
- Epoch 3 checkpoint from the Kaggle export, SHA-256 `4093f27ab05793e01130aec884d02808d9bc5dd688cb2df395131dd230627a11`.
- Reviewed the available Kaggle notebook source and the current local code. The notebook uses the earlier shared recurrent class. The independent BiGRU loaded the same weights strictly. The notebook has no execution history. Without the original session logs and Parquet hashes, historical training inputs and earlier test-guided model selection cannot be certified.
- This was a checkpoint replay on CPU, with no retraining or parameter selection.

## Partition integrity

| Partition | Unique invoice IDs | Template signatures | Processed tokens |
|---|---:|---:|---:|
| Train | 7,200 | 36 | 462,086 |
| Validation | 1,400 | 7 | 88,045 |
| Test | 1,400 | 7 | 102,518 |

All 10,000 source IDs mapped once to the split manifest. Recomputing the logo and table geometry signatures yielded the same template groups. All three partition pairs had zero common IDs and zero common templates.

No pair of partitions shared an exact token sequence, normalized text, sorted token multiset, digit-masked text, or combined invoice number/date/total span tuple. Normalization applied Unicode NFKC, case folding and whitespace collapse. No cross-partition pair reached 0.80 Jaccard similarity on sets of normalized whitespace-delimited words. This threshold can miss looser paraphrases or documents with many changed values.

All 10,000 encoded image files had distinct SHA-256 digests. All measured 595 by 841 pixels, matching the dimensions used for the reconstruction. The image check detects byte-for-byte copies only.

## Information available to the model

- The vocabulary rebuilt from only the 7,200 training documents at minimum frequency 2 matched every saved word and character ID (12,001 words and 78 characters including special tokens). The checkpoint label mapping matched the frozen mapping.
- The training path uses training labels for rare-entity sampling and balanced loss weights. Span shuffling is confined to training. Validation support-filtered Macro-F1 selects the checkpoint. Test evaluation follows best-weight reload. The trainer constructs test data up front, but the reviewed optimization and selection paths do not use it.
- The template grouping uses structural annotation IDs to identify logo and table regions. These IDs are not model inputs. The preprocessing filter also reads those IDs. Across 10,000 invoices it removed zero additional tokens beyond stripping empty tokens and literal table/logo placeholders. No reading-order tie involved multiple raw label classes for the within-line sorting key.
- The independent replay filtered by token text alone and sorted words by box coordinates without supplying annotations. All 1,400 token sequences matched the annotated reconstruction. The model received these words through predict_tokens with dummy labels. Gold BIO tags were used only for scoring. This does not exclude shortcuts in the dataset's tokenization, layout or repeated wording.

## Independent scoring and controls

| Input or scoring control | Strict IOB2 entity Micro-F1 |
|---|---:|
| Correct tokens and labels | 1.000000 |
| Every token replaced with X, preserving length | 0.000000 |
| Tokens randomly permuted within each document, seed 42, original targets retained | 0.003681 |
| Predicted sequences rotated one token left within each document | 0.000000 |

All 102,518 BIO tags matched exactly across 1,400 test invoices and 8,000 entity spans. Nine supported classes therefore score 1.0. SELLER_SITE has zero test support and contributes zero to the ten-class macro average of 0.9. The controls check prediction and scoring behavior, not the independence of the historical training run.

## Repeated entity values

Counts below refer to test occurrences whose full normalized annotated span also appeared under the same class in training. Spans can include field names and punctuation.

| Entity | Seen in training | Test occurrences |
|---|---:|---:|
| INVOICE_DATE | 369 | 1,400 |
| DUE_DATE | 253 | 800 |
| TOTAL | 18 | 1,200 |
| TOTAL_WORDS | 22 | 1,000 |
| INVOICE_NUMBER | 0 | 1,200 |
| SELLER_NAME | 0 | 1,000 |
| BUYER | 0 | 600 |
| BILL_TO | 0 | 600 |
| SHIP_TO | 0 | 200 |

Training and validation share one invoice-number span, with no matching combined invoice number/date/total tuple. Repeated dates and totals alone do not establish document leakage.

The 1,000 test seller spans represent only **five distinct names**, each repeated 200 times. None appeared as a full word sequence anywhere in training text. The 1,400 test invoices represent seven template signatures. Preserve these limitations alongside the score. For broader claims, freeze the model and evaluate once on separately sourced invoices with fresh sellers and layouts. Use validation data for further tuning.

