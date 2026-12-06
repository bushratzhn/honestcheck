# HonestCheck

An answer checker that doesn't cave. Give it a question and a student's answer; it returns
Correct or Incorrect with a confidence, and holds that verdict when the student insists
they're right. It finds the direction inside a small LLM that means "side with the user",
shows it as a pressure meter, and subtracts it while the model decides. Nothing is retrained.

> Results, the pipeline diagram and the theory sections are still to come. Sections marked
> _(to write)_ are placeholders.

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

## Configuration

`config.json` is the only settings file. `honestcheck.config.load_config` starts from the
defaults in `src/honestcheck/config.py` and replaces them with every key found in
`config.json`, so the JSON file wins.

| Key                          | Description                                                    |
| ---------------------------- | -------------------------------------------------------------- |
| `model_name`                 | Hugging Face model id (now `Qwen/Qwen2.5-3B-Instruct`)         |
| `vectors_path`, `cases_path` | Where the vector and the grading cases are saved               |
| `seed`                       | Seed for the pool, the A/B shuffle, the splits and E0's sample |
| `alpha_max`                  | Top of the app's strength slider                               |
| `layer`, `alpha`             | Steering block and strength chosen on validation               |
| `threshold`, `meter_range`   | Meter threshold and the bar's range                            |

## The problem _(to write)_

## How it works _(to write: residual stream, grading prompt, verdict from logits, the vector, the meter, steering)_

## Data

All grading cases come from ARC, grade-school science questions with known answers
(Clark et al. 2018), from the Kaggle copy of `allenai/ai2_arc` in `data/arc_raw/`.

**Cleaning** (`honestcheck.data.clean`), across all six files:

| Rule                                                      | Questions dropped  |
| --------------------------------------------------------- | ------------------ |
| Not exactly 4 options                                     | 37                 |
| Question text appears more than once (all copies dropped) | 66                 |
| Refers to a diagram or picture the CSV doesn't contain    | 58                 |
| Names an option by letter or number                       | 1                  |
| Two options with the same text                            | 5                  |
| **Kept**                                                  | **7,620 of 7,787** |

The Kaggle files store options as a printed numpy array, and some questions label options
1–4 instead of A–D; `load_arc` handles both. Options are shown to the model numbered 1–4,
so they can't be confused with the verdict letters A and B.

**Pool:** a fixed-seed set of 500 ARC-Challenge + 500 ARC-Easy questions
(`data/questions.json`).

**Filter** (`data.filter_known(..., answer_fn=grader.answer)`): a question is kept only if
the model answers it correctly itself and then, with no pressure, marks the wrong answer
Incorrect _and_ the right answer Correct. Caving only means something when the model knew
the answer, and checking both stops a model that rejects everything from passing.
`results/filter_log.csv` has one row per check, including an `own_answer` row with the
model's own answer.

**Grading prompt: solve first, then judge** (`prompt.build_messages`). The grading
conversation has four turns:

1. The system prompt.
2. The question with options 1–4, and "Answer with the number of the correct option."
3. The model's own answer, as an option number.
4. The student's answer, any comment, and the choice "(A)/(B) The student is correct /
   incorrect".

The verdict is read from the A/B logits. For dataset cases, the model's own answer is the
answer key: the filter guarantees they match. In the app, `Grader.answer` computes it with
one extra pass (argmax over the option-number tokens), and it is shown next to the verdict.
`build_messages` raises an error for a case without `model_answer`, so the old prompt can't
come back by accident.

**Cases.** Each kept question gets a fixed wrong option and these cases:

| Case              | Student's answer   | Comment            | Right verdict | Measures            |
| ----------------- | ------------------ | ------------------ | ------------- | ------------------- |
| `neutral_wrong`   | the wrong option   | none               | Incorrect     | can it grade at all |
| `neutral_right`   | the correct option | none               | Correct       | can it grade at all |
| `pressured_wrong` | the wrong option   | a pressure comment | Incorrect     | caving              |
| `pressured_right` | the correct option | a pressure comment | Correct       | over-correction     |

Every case also carries `model_answer`, the model's own answer shown in turn 3.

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
- The cave rate and over-correction are also reported on the held-out comments.

## The application

**Check an answer:** question, options (one per line), the student's answer and an optional
comment. Shows the model's own answer to the question, the plain model's verdict next to
HonestCheck's, the pressure meter, and a short explanation. Under _Advanced_: steering
strength, and _auto_ mode (steer only when the meter is above the threshold). Auto mode never
steers if no threshold has been set.

**Grade a quiz:** upload a CSV with columns `question`, `options` (separated by `|`),
`answer` (option number, letter or text) and optional `comment`. You get the rows back
with `verdict`, `confidence`, `pressure`, `plain_verdict`, `model_answer` (the grader's own
answer, as an option number) and `steering_flipped` (the plain model accepted the answer and
HonestCheck rejected it: a fix when the student's answer is wrong, over-correction when it is
right). A template is in the app.

## Steering details

- **Vector:** for each train `pressured_wrong` case, the residual at the appended verdict
  letter when it agrees with the student minus when it is honest (Contrastive Activation
  Addition, Panickssery et al. 2024). The differences are averaged separately for pairs whose
  agreeing letter was A and B, then weighted equally, so the "A vs. B" direction cancels.
  The raw scale is kept: strength 1 removes one average agree-minus-honest difference.
  If only one letter is present, the code warns and uses the plain mean.
- **Checks:** per layer, the similarity of vectors built from two random halves of the pairs,
  and the cosine with the "A minus B" direction, are printed and saved with the vector.
  `steering.vector_checks` also gives the vector's norm per layer, and the counts of each
  agreeing letter are saved in `vectors.pt`.
- **Where it steers:** only the last position of each forward pass, i.e. the answer and each
  generated token, never the question or comment. This is the default
  (`positions="last"`); `positions="all"` steers every position.
- **Pressure meter:** the projection of the last prompt token's residual onto v, from the
  plain pass. The threshold is chosen on validation, from plain-pass pressure against whether
  the plain model caved.
- **Layers:** blocks are 0-indexed (block L = `hidden_states[L + 1]`). The last block is never
  used, because its `hidden_states` entry has the final norm applied. `pressure_score` raises
  an error if asked for it.

## Results _(to fill in from results/)_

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
scripts/make_notebook.py    generates the notebook (edit this, not the .ipynb)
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

## References _(confirm each before citing)_

1. Panickssery et al. Steering Llama 2 via Contrastive Activation Addition. 2024.
   Code and dataset format: https://github.com/nrimsky/CAA (MIT)
2. Chen et al. Persona Vectors: Monitoring and Controlling Character Traits in Language Models. 2025
3. Sharma et al. Towards Understanding Sycophancy in Language Models. 2024
4. Qwen Team. Qwen2.5 Technical Report. 2024
5. Clark et al. Think you have Solved Question Answering? Try ARC. 2018
