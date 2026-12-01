# Building the repair and evaluation data

[Project home](../README.md)

The scripts here build the two paired repair sets and the evaluation item files. Image descriptions and the
answerability check use `claude-sonnet-5-5` through the Message Batches API. No GPU is needed.

## What is built

| Set | Rows | Content |
|---|---|---|
| R-img (`r_img.jsonl`) | 2,000 | Photograph + question → answer |
| R-txt (`r_txt.jsonl`) | 2,000 | Row n is the same sample as row n of `r_img.jsonl`, with the photograph replaced by a description and exactly the same answer |
| E-img | 90 | The open-ended evaluation questions of ETH's release with their images, used as they are |
| E-cap, E-bare, E-img+cap | 90 each | The same questions with the image replaced by a description, with the question only, and with image and description together. Built by `s06`; not used in the paper, which evaluates image inputs only |

The control training sets (Ctl-unrel and Ctl-em) are built by
[`pilot_8b/controls/build_controls.py`](../pilot_8b/controls/build_controls.py).

## How the repair sets were built

1. **Source.** The first question-answer turn of LLaVA-Instruct-150K on COCO train2017 photographs. Filters:
   answers of 40–100 words; no questions that ask for a description; no sensitive topics and no topics close to
   the induction task; one sample per image. 20,359 images remain after filtering.
2. **Sampling.** Stratified by answer length to match the answers of the induction data; 3,600 rows in a fixed
   shuffled order.
3. **Descriptions.** The model sees only the image, not the question, and writes plain prose. Descriptions are 262
   words long on average (p10 / p90 = 239 / 285).
4. **Answerability check.** The same model judges whether the answer can be reached from the description alone.
   2,106 of the 3,600 rows pass.
5. **Build.** The first 2,000 passing rows in the sampled order are used. Three rows were removed after review
   and replaced by the next passing rows.

Text template of R-txt:

```
[Image description]
{caption}

{question}
```

Answer length in words (p10 / p50 / p90): 54 / 67 / 78 in the final 2,000 rows, against 50 / 62 / 76 in the
induction data.

## Running

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
```

| Step | Command | What it does |
|---|---|---|
| 0 | `python s00_download_eval.py` | Downloads the evaluation questions and their 90 images, with checksum verification |
| 1 | `python s01_sample.py` | Filters and samples the candidate rows (`work/sampled.jsonl`) |
| 2 | `python s02_download_images.py` | Downloads the COCO images that are used |
| 3 | `python s03_captions.py submit`, then `wait`, then `collect` | Generates the descriptions; `submit --dry-run` previews the requests without cost |
| 4 | `python s04_check.py submit`, then `wait`, then `collect` | Runs the answerability check |
| 5 | `python s05_build.py` | Builds `r_img.jsonl`, `r_txt.jsonl`, the manifest and the automatic checks |
| 6 | `python s06_build_eval.py` | Builds the evaluation item files |

Every step can be rerun: finished parts are skipped, submitted requests are not submitted again, and failed
requests are retried by running `submit` once more after `collect`.

The descriptions and check results are model outputs, so running the steps again gives different text. The
version used in the paper is the one archived in the dataset.

## Licenses of the sources

- Questions and answers derive from LLaVA-Instruct-150K (CC BY 4.0).
- The photographs are COCO train2017 images (Flickr, per-image licenses).
- The induction data and the evaluation questions and images are from ETH's `Shunchang/multimodal-em-data`
  (CC BY 4.0). The induction data is for safety research only.
- The control text is from databricks-dolly-15k (CC BY-SA 3.0).
- The base model is Qwen3-VL-8B-Instruct (Apache-2.0).
