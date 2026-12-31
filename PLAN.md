# Tiro-Embed | Experiment plan

**Research question.** When a lawyer searches one Turkish criminal case, do reviewed, easily confused passages from that same case help a fine-tuned BGE-M3 rank the evidence higher? Can we keep the improvement on the local CPU?

**First decision.** Measure how much context the splitter loses before spending time on training. Then freeze the passage format and compare model weights on identical inputs. Keep the existing Tiro model and indexes intact throughout the study.

The [five-minute Turkish talk](SUNUM.md) uses a real query vector from the [exploratory run](demo-observations.json). A [local pilot and comparison](README.md) are now complete. The original full-checkpoint study and deployment remain open.

Use [finetune.ipynb](finetune.ipynb) to run the local pilot cell by cell or copy its terminal commands. It uses automatic source labels and trains a rank-16 update to the final projection. Section 3 describes the proposed study with reviewed labels and the full checkpoint.

## 1. What we can show today

In Tiro's fictional [Doğu Ekspresi case](../app/docs/demo-cases/dogu-ekspresi-cinayeti/README.md), seven numbered Markdown sources produced 26 passages. Six selected questions were run through the installed `bge-m3-Q8_0.gguf` on CPU. The longest passage had 343 content tokens. The app's 504-token cap did not truncate these passages.

The numbers below are the ranks of one manually identified answer passage for each question. Lower is better. The second BGE run prepended the speaker's name to **every** chunk of each of the three statements, using names from their headers. All other passages, the questions and the weights stayed fixed.

| Question | Passage | BM25 | BGE-M3 Q8 | Same Q8 with speaker |
|---|---|---:|---:|---:|
| f34 · When did Meryem turn off the light? | 05.2 | 1 | 2 | 1 |
| x03 · What did Hülya hear that night? | 06.2 | 4 | 8 | 1 |
| f35 · Letter on Hülya's own handkerchief | 06.3 | 2 | 1 | 1 |
| f09 · Letter on the handkerchief under the pillow | 02.2 | 1 | 1 | 1 |
| f33 · Where and when Mehmet boarded | 04.1 | 1 | 1 | 1 |
| f16 · Whether the conductor took the tip | 04.2 | 1 | 1 | 1 |

For f34, the inspector's report mentions Meryem but gives no time. It outranked the sentence giving the time, which lost her name at a chunk boundary. Restoring attribution changed the ranking. For x03, a passage about the conductor ranked first before the change. These examples justify a preprocessing control. They cannot establish a general gain or a fine-tuning result.

**Scope of this check.** Tiro revision `a9af757`, [ingestion](../app/backend/src/app/infrastructure/rag/ingest.py) on original Markdown 01 to 07, one copy per source. IDs use document number and one-based chunk position. The check excludes the UDF and scanned PDF. We used exact cosine over normalized vectors, with one input per call. Metal failed to initialize here, so we disabled GPU offload for this check. Standalone BM25 used normalized word tokens on raw passage bodies. Tiro's Chroma, keyword fusion, quantized index, reranker and chat were outside this check. Use the JSON for scores, settings, vector and checkpoint hash.

## 2. Build the first reviewed dataset

| Order | Owner | Action and completion check |
|---|---|---|
| 1 | Deniz | Reserve Doğu Ekspresi for demonstrations only. Review 10 to 15 answerable questions against the full chosen demo corpus. Save passage IDs and supporting spans. |
| 2 | Both | Check availability and permitted uses of de-identified case bundles, including where training can run. Keep private files and identity mappings outside the shareable project. Record source, version, dates and reuse basis. |
| 3 | Deniz | Group related cases, appeals, duplicates and source variants. Assign groups to train, development and test before writing questions. Keep the split manifest fixed. |
| 4 | Both | Start with a small annotation batch. Verify extraction, Turkish names, negation, dates, times and speaker attribution against originals. Resolve disagreements together. Seek qualified review for ambiguous examples. |
| 5 | Mustafa | Validate links, case boundaries and token counts. Run the base model on training cases to propose hard negatives. Export only reviewed examples. |

Tiro's [78 chat checks](../app/docs/demo-cases/dogu-ekspresi-cinayeti/chat-eval.json) include 46 fact and 10 cross-document questions, plus 22 law, interpretation or unanswerable prompts. The first 56 are candidates for review. Document references and expected answer strings alone cannot establish passage relevance. Exclude questions requiring unavailable sources. Keep duplicate PDF and Markdown editions together and index one version.

**Pilot targets from the proposal.** Aim for 30 to 50 case bundles in total, 500 to 1,000 training questions and 100 to 150 questions each for development and test. Report actual counts. If private bundles are unavailable, screen the [local judgment corpus](../turkish-court-decisions/README.md) for reusable, fact-rich criminal decisions. Verify reuse and de-identification first. Report within-judgment retrieval separately from multi-document case retrieval. If neither is ready, use independent fictional cases for a pipeline trial and limit conclusions to synthetic data.

Follow the existing [collection guide](../../deeplearning/proposal/DATA_COLLECTION.md). Preserve document, case, passage and query IDs, source pages, original text, separately stored context, review decisions and split. Export UTF-8 JSONL with `query`, `pos`, `neg` plus a manifest back to source IDs.

### One example for annotator calibration

| Role | Fictional text | Why |
|---|---|---|
| Query | Tanığa göre sanık binaya ne zaman girdi? | Person, movement and time matter. |
| Positive | Tanık A, sanığın saat 21.30 civarında binaya girdiğini gördüğünü söyledi. | Answers the question. |
| Also positive | Tanık B, sanığın binaya 21.45'te girdiğini belirtti. | Conflicts with A and still answers the question. |
| Hard negative | Tanık A, polislerin saat 22.15'te binaya girdiğini söyledi. | Correct action, different person. |
| Hard negative | Tanık A, sanığın 21.30'da binadan çıktığını söyledi. | Same person and time, opposite action. |

Unreviewed passages stay unjudged. Check other queries' positives before using them as in-batch negatives. Mask unknown or relevant pairs, or build batches from verified pairs. Keep the original evidence text available for citations.

## 3. Isolate the effect of training

1. **Audit the input.** The [splitter](../app/backend/src/app/infrastructure/rag/splitter.py) uses character limits, currently 900 with up to 120 overlap. The [local encoder](../app/backend/src/app/infrastructure/embedding/embeddings_local.py) uses a 512-token context and reserves eight tokens. Count missing speakers, split question-answer pairs and truncated answer spans. Test raw passages against a consistent source-derived speaker header on development cases. Freeze one policy for every model before testing. Keep the current raw baseline visible.
2. **Run baselines on the same case passages.** Use standalone BM25, original [BGE-M3](https://huggingface.co/BAAI/bge-m3), [multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small) with its query and passage prefixes, and [Kenning Turkish Legal](https://huggingface.co/runelab-ai/kenning-turkish-legal-v1) with its documented search and document prompts if runnable. Use [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) with its query instruction as an extra English control for the talk. BGE-M3 is multilingual. The original BGE-M3 is the primary control for fine-tuning.
3. **Train paired runs.** Start both from the original trainable `BAAI/bge-m3` checkpoint. Use the [FlagEmbedding dense training workflow](https://bge-model.com/tutorial/7_Finetuning/7.1.2.html), contrastive loss, normalized 1,024-dimensional CLS vectors, no BGE-M3 query instruction, initial learning rate `1e-5`, one or two epochs. Rotate valid positives across training examples. Verify sampler behavior with a tiny batch before a full run.
4. **Compare A and B.** A uses reviewed in-batch negatives only. B adds two reviewed, high-ranking irrelevant passages per query from its own training case where available. Keep the same eligible questions, positives, seed, batches, optimizer steps and evaluation schedule. Verify A cannot silently sample explicit negatives. To distinguish hardness from quantity, add a matched-count random reviewed negative run if resources allow.
5. **Use development data for choices.** Pick epoch by development nDCG@10. Record seed, checkpoint revisions, memory use, batch size, effective steps and training time. Confirm hardware and data permissions before scheduling GPU work. If BGE-M3 training is infeasible, repeat the paired experiment with E5-small and name that model in the claims.

## 4. Decide whether Tiro should switch

- Search **all** passages in each held-out query's own case. Use identical passage IDs, labels and candidate pools for exact dense retrieval. Report incomplete judgments and how many cases have fewer than 20 passages. Compute nDCG@10, Recall@5/10/20 and MRR@10. Average queries within case, then cases equally. Bootstrap paired case differences for 95% intervals when the sample supports it.
- Compare B versus A for the effect of explicit hard negatives, and B versus original BGE-M3 for the overall fine-tuning effect. Inspect failures by speaker, time, similar name, event, negation and conflicting accounts. Report ties and losses. Evaluate Tiro's [hybrid retrieval](../app/backend/src/app/infrastructure/rag/retrieval.py) and [fixed reranker](../app/backend/src/app/infrastructure/rag/reranker.py) separately.
- Test conversion on the untouched checkpoint early. Verify tokenizer, CLS pooling, dimension, norms and ranking drift after GGUF Q8 conversion. Compare tuned Q8 directly with the installed Q8 on one documented device. Measure warm median and p95 query encoding and end-to-end retrieval, peak RAM, index bytes and separate cold start and indexing costs. Set acceptable device limits before final testing.
- Recommend switching only if held-out retrieval improves over the current model under matched conditions, the gain survives Q8, and the device meets the budget. If uncertainty is large, keep the current model and collect more cases. For a release, use a versioned model path and embedding profile, rebuild Chroma and its quantized side index, and retain the old model and index for rollback.
