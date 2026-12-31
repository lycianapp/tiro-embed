# Tiro-Embed local pilot

**Keep the installed BGE-M3 for now.** A small fine-tune improved retrieval of evidence types. The more specific factual questions showed a small drop. The [separate pilot checkpoint](local/tiro-embed-pilot-v1-Q8_0.gguf) is for experiments. Training and export leave Tiro's active model and indexes alone.

## Presentation

Open the [standalone HTML](output/Tiro-Embed.html) directly. It includes the slides, images, notes, 26 fictional passages, vectors for both models and 24 example questions. Slide 8 replays three recorded Gemma answers. For other questions the browser searches the Turkish text and quotes a matching passage. Nothing needs to listen on a port.

For **live GGUF inference** on this Mac, double-click [Sunum.command](Sunum.command). It opens the same HTML in Electron and sends questions directly to a local Python process. On slide 7, choose **Embed** to run both encoders. On slide 8, enter a Turkish question and click **Ask**. Tiro-Embed v1 retrieves four passages. The local Gemma 4 12B model reads them and writes an answer. Click a passage to verify the answer. Each question stands alone.

Press **N** for notes and **F** for full screen. Slides 3 and 4 explain the data split and JSONL format. Slide 6 opens the training function. To rebuild the HTML after changing the slides or code, run `../app/backend/.venv/bin/python presentation.py build`. Set `TIRO_DEMO_LLM` to use a different local chat GGUF.

## Try the comparison

Run these commands from the embedding directory. The first example is a win and the second is a regression. The demo searches the 26 fictional passages in memory and encodes the question live with both models. It does not open a Tiro database.

```sh
../app/backend/.venv/bin/python demo.py f20
../app/backend/.venv/bin/python demo.py f05
../app/backend/.venv/bin/python demo.py "Hülya Hatun olay gecesi ne duyduğunu söyledi?" --full
```

## Results on this Mac

| Question set | Installed Q8 | Pilot Q8 | Change in nDCG@10 |
|---|---:|---:|---:|
| 41 source-type questions, 11 unique prompts, 12 held-out judgments | 0.7654 | 0.8190 | +0.0535 |
| 24 additional factual questions on the same 12 judgments | 0.9664 | 0.9445 | -0.0219 |
| 24 questions on Tiro's fictional Doğu Ekspresi case | 0.7733 | 0.7880 | +0.0146 |

Scores use binary relevance, exact cosine retrieval and equal weight per judgment. The last two rows are exploratory checks written or selected after training. Their supporting paragraphs were identified by the assistant. None of the three sets have independent human review. Their scores should stay separate.

For the first row the pilot improved 9 judgments, tied on 1 and declined on 2. The paired case bootstrap 95% interval for the change was [+0.0031, +0.0994]. It does not account for template reuse or label errors. Recall@5 moved from 0.8043 to 0.8096. MRR@10 moved from 0.7469 to 0.7917. Ten of twelve judgments have fewer than 20 passages. Recall@20 has little diagnostic value here.

BM25 scored 0.5462. Before merging, training with in-batch negatives scored 0.8020 and adding two explicit negatives scored 0.8193. The difference of +0.0173 has a paired interval of [-0.0205, +0.0543]. The contribution from adding negatives remains uncertain. The experiment also changes their count.

On the M4 MacBook Air with 24 GB, one CPU pass over 48 warm queries gave median/p95 encoding times of 18/35 ms for the original and 22/63 ms for the pilot. Peak process RSS was about 1,446 MiB for each. Encoding 166 test passages took 16.9 and 17.8 seconds respectively. Each GGUF is 634,553,760 bytes. These single passes include runtime noise. They do not measure full hybrid search, Chroma indexing or chat.

[Retrieval metrics](local/evaluation.json) · [Training log](local/training.json) · [Base probes](local/base-probes.json) · [Pilot probes](local/pilot-probes.json)

## What the training examples represent

Slide 3 traces the first training row to Yargıtay decision `yargitay:553411800`. In the [source dataset at the pilot revision](https://huggingface.co/datasets/lycianapp/turkish-court-decisions/tree/7c126c4ac943fb06a86fb6eb44855ac830097f59/data/yargitay), the record is in `train-00010-of-00017.parquet`. Its witness passage begins on line 33 of the record’s `text` field. The corpus supplies the decision text. Our code supplies the questions and labels.

For a larger training set, the command below keeps the original validation and test cases, scans all Yargıtay courts labeled Ceza and allows up to 60 passages per decision. The expanded set has 43 training decisions, 672 training passages and 160 training questions. Its seven extra decisions also qualify using just the original court and the higher passage limit. The reported model scores come from the original 60 decisions.

```sh
TIRO_EMBED_DIR=local/all-criminal-chambers ../../deeplearning/math-work/.venv-gemma/bin/python prepare.py \
  --all-criminal-chambers --max-passages 60 --limit 1000 --extend-training-from local/cases.jsonl
```

The local [court corpus](../turkish-court-decisions/README.md) revision `7c126c4` declares CC0. Of 11,045,085 judgments, 4,486,745 have Yargıtay court labels containing “Ceza”. Of these, 38,331 have at least 10,000 characters. The pilot uses Ceza Genel Kurulu decisions, 10,000 to 65,000 characters. [Discovery counts](local/discovery.json) show 835 extractable evidence sections after topical filtering and 531 after additional identifier screening. The rules retained 63 eligible judgments. We used 60, prioritizing those with statements.

The [working corpus](local/cases.jsonl) has 801 passages. Search covers the extracted evidence section of each judgment. Passages are original paragraphs over 50 characters, split at 900 characters. The longest input was 280 content tokens. We excluded repeated docket numbers, hashes and substantial shared wording, and checked for exact passage overlap. Related appeals may still require manual grouping.

| Split | Judgments | Passages | Query records |
|---|---:|---:|---:|
| Training | 36 | 484 | 135 |
| Development | 12 | 151 | 45 |
| Test | 12 | 166 | 41 |

Paragraph openings suggest one of 12 evidence types. Each type has a distinct question wording per split. **Only 12 distinct training prompts** occur in the 135 records. Matching paragraphs serve as weak positives. The two highest-scoring passages attributed to other types in the same training judgment serve as candidate negatives. These rules can miss alternative answers and confuse sources. The [training export](local/train-weak.jsonl) and [review queue](local/review-input.jsonl) share line order. The queue contains passage IDs, source text and confusions for each candidate. Keep reviewer decisions separate from generated files.

We used the local corpus because [Turkish Legal QA Triplets](https://huggingface.co/datasets/yunus-emre/tr-legal-triplets) focuses on provisions and generated negatives, [Mizan case law](https://huggingface.co/datasets/newmindai/caselaw-retrieval) covers civil decisions, and [TCK-QA](https://github.com/drbetulay-hub/TCK-QA-benchmark) addresses penal code questions. None supplies the required within-case criminal evidence labels.

**Data handling.** This run stayed local. The metadata license and automated filters do not establish anonymization or permission to redistribute individual records. Keep the generated local directory private, verify original publication, and review retained text before sharing. See [FSEK Article 31](https://mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe?MevzuatNo=5846&MevzuatTertip=3&MevzuatTur=1) and [KVKK anonymization guidance](https://www.kvkk.gov.tr/SharedFolderServer/CMSFiles/bc1cb353-ef85-4e58-bb99-3bba31258508.pdf).

## Method and reproduction

Open [finetune.ipynb](finetune.ipynb) for the step-by-step plan, editable PyTorch training loop and matching terminal commands. Select `../../deeplearning/math-work/.venv/bin/python` as the Jupyter kernel and choose **Run All**. The notebook reuses the prepared inputs when available and writes to `local/notebook/` via `TIRO_EMBED_DIR`. The commands below default to `local/` when that variable is unset.

The offline environment had the Tiro Q8 GGUF, CPU PyTorch and llama-cpp-python 0.3.35. The original full-precision training checkpoint was unavailable. This pilot uses a rank-16 update to the final feed-forward down projection, with 81,920 trainable parameters. Cached CLS activations let PyTorch differentiate through the update, residual, final layer normalization and L2 normalization. Earlier weights remain fixed. AdamW used learning rate 0.002, temperature 0.05, up to eight epochs and seed 2626. Each batch uses different source roles. Both runs saw the same queries and sampled positives. Development nDCG@10 selected the explicit-negative run at epoch eight.

The exporter merges the update into a copy and requantizes only the changed weight matrix. Minimum cosine between the adapted and exported vectors was 0.999996 on the test inputs. A second native baseline pass without feature capture produced identical vectors. This method differs from the proposed full-checkpoint training. The encoder hook and GGUF reader target this Mac's installed llama.cpp and verified model hash.

To reproduce, use the existing Python environments below. Commands regenerate local outputs. Preserve any independent annotations separately.

```sh
DATA_PY=../../deeplearning/math-work/.venv-gemma/bin/python
TRAIN_PY=../../deeplearning/math-work/.venv/bin/python
APP_PY=../app/backend/.venv/bin/python
"$DATA_PY" prepare.py --scan
"$APP_PY" encode.py --capture
"$TRAIN_PY" experiment.py train
"$APP_PY" encode.py --output local/base-test.npz --test-only
"$APP_PY" encode.py --model local/tiro-embed-pilot-v1-Q8_0.gguf --output local/export-test.npz --test-only
"$APP_PY" experiment.py evaluate
"$APP_PY" probes.py base
"$APP_PY" probes.py pilot
"$APP_PY" review.py
```

**Next experiment.** Replace coarse prompts with case-specific questions about people, events, times and conflicting statements. Review every plausible answer before mining negatives. Reserve new case groups for a blinded test. Collect permissioned full case bundles before drawing conclusions about the actual product. Recheck the final model through hybrid retrieval and the fixed reranker before considering an index rebuild.
