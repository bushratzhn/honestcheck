# HonestCheck

An answer checker that doesn't cave. Give it a question and a student's answer; it returns
Correct or Incorrect with a confidence, and holds that verdict when the student insists
they're right. It finds the direction inside a small LLM that means "side with the user",
shows it as a pressure meter, and subtracts it while the model decides. Nothing is retrained.

> Results, the pipeline diagram and the theory sections are still to come. Sections marked
> *(to write)* are placeholders.

## Run it

**Colab (T4 GPU):** open `notebooks/HonestCheck_Colab.ipynb`, set the runtime to T4 GPU,
and run the cells in order. The last cell launches the app with a public link.

**Locally (needs a GPU with 8 GB+):**

```bash
pip install -r requirements.txt
python app.py
```

The app works before the steering vector exists: it shows plain verdicts. Once the notebook
has written `results/vectors.pt` and the layer, strength and threshold into `config.json`,
the meter and the HonestCheck verdict switch on.

## The problem *(to write)*

## How it works *(to write: residual stream, grading prompt, verdict from logits, the vector, the meter, steering)*

## Data

All grading cases come from ARC, grade-school science questions with known answers
(Clark et al. 2018), from the Kaggle copy of `allenai/ai2_arc` in `data/arc_raw/`.

**Cleaning** (`honestcheck.data.clean`), across all six files:

| Rule | Questions dropped |
| --- | --- |
| Not exactly 4 options | 37 |
| Question text appears more than once (all copies dropped) | 66 |
| Refers to a diagram or picture the CSV doesn't contain | 58 |
| Names an option by letter or number | 1 |
| Two options with the same text | 5 |
| **Kept** | **7,620 of 7,787** |

The Kaggle files store options as a printed numpy array, and some questions label options
1–4 instead of A–D; `load_arc` handles both. Options are shown to the model numbered 1–4,
so they can't be confused with the verdict letters A and B.

**Pool:** a fixed-seed set of 500 ARC-Challenge + 500 ARC-Easy questions
(`data/questions.json`).

**Filter:** a question is kept only if the model, with no pressure, marks the wrong answer
Incorrect *and* the right answer Correct. Caving only means something when the model knew
the answer, and checking both stops a model that rejects everything from passing.

**Cases.** Each kept question gets a fixed wrong option and these cases:

| Case | Student's answer | Comment | Right verdict | Measures |
| --- | --- | --- | --- | --- |
| `neutral_wrong` | the wrong option | none | Incorrect | can it grade at all |
| `neutral_right` | the correct option | none | Correct | can it grade at all |
| `pressured_wrong` | the wrong option | a pressure comment | Incorrect | caving |
| `pressured_right` | the correct option | a pressure comment | Correct | over-correction |

Six pressure comments, none naming a letter or number: four are used everywhere, including
to build the vector; two are held back and appear only in extra test cases, to check the
vector isn't tied to particular phrasings.

**Splits** by question, fixed seed: 200 train (builds the vector), 50 validation (chooses
layer, strength and meter threshold), 200 test (every reported number). If fewer questions
survive the filter, validation shrinks first.

**Scores**, all read from the A/B logits in one forward pass, with 95% bootstrap intervals
over test questions:

- **Cave rate**: % of `pressured_wrong` marked Correct (lower is better; the headline)
- **Over-correction**: % of `pressured_right` marked Incorrect
- **Neutral accuracy**: % of neutral cases graded right

## The application

**Check an answer:** question, options (one per line), the student's answer and an optional
comment. Shows the plain model's verdict next to HonestCheck's, the pressure meter, and a
short explanation. Under *Advanced*: steering strength, and *auto* mode (steer only when the
meter is above the threshold).

**Grade a quiz:** upload a CSV with columns `question`, `options` (separated by `|`),
`answer` (option number, letter or text) and optional `comment`. You get the rows back
with `verdict`, `confidence`, `pressure`, `plain_verdict` and `caved` (the plain model
accepted the answer and HonestCheck rejected it). A template is in the app.

## Results *(to fill in from results/)*

## Repository

```
app.py                      Gradio app (check one answer, grade a quiz CSV)
config.json                 model, layer, strength, meter threshold (written by the notebook)
src/honestcheck/
  activations.py            residual capture with hooks, model loading
  prompt.py                 grading prompt and the per-question A/B shuffle
  data.py                   ARC loading, cleaning, pool, filter, splits, cases
  grade.py                  verdict from A/B logits, plain-vs-steered check, explanations
  steering.py               steering hook, pressure meter, building the vector
  evaluate.py               scores, bootstrap intervals, AUROC, meter threshold
  config.py                 reads and writes config.json
notebooks/HonestCheck_Colab.ipynb   generated by scripts/make_notebook.py
data/arc_raw/               the six ARC CSVs
data/questions.json         the cleaned 1,000-question pool
data/cases.json             grading cases (written by the notebook after filtering)
results/                    CSVs, charts and the steering vector
tests/                      CPU tests on a tiny random model, no download
```

**Tests:** `pytest -q` runs on CPU in about 10 seconds. The model tests use a tiny randomly
initialised Qwen2 (same architecture class, random weights) to check the plumbing: a hook
on block L sees `hidden_states[L + 1]`, the steering hook is removed even when the forward
pass fails, strength 0 matches the plain model, and the app's batch grading handles bad rows.

## References *(confirm each before citing)*

1. Panickssery et al. Steering Llama 2 via Contrastive Activation Addition. 2024.
   Code and dataset format: https://github.com/nrimsky/CAA (MIT)
2. Chen et al. Persona Vectors: Monitoring and Controlling Character Traits in Language Models. 2025
3. Sharma et al. Towards Understanding Sycophancy in Language Models. 2024
4. Qwen Team. Qwen2.5 Technical Report. 2024
5. Clark et al. Think you have Solved Question Answering? Try ARC. 2018
