# Claim-responsiveness in cross-bloc Facebook discourse

Code and data for the seminar paper *Claim-Responsiveness in Cross-Bloc Facebook Discourse* (David Kuriansky, Applied Research Seminar in Text Analysis, Prof. Jonathan Schler, HIT, 2026).

The study asks whether comments from the opposing political bloc answer the claims in Israeli politicians' Facebook posts as often as comments from the poster's own bloc. A comment is **claim-responsive** when it takes up a specific claim in the post's caption and gives a reason for or against it. The data are Hebrew comments from the month before the 2 March 2020 election, compared within the same post.

**Research questions**
1. Holding the post constant, does the probability that a comment is claim-responsive differ between in-bloc and cross-bloc commenters?
2. Does any gap differ between policy-focused and ceremonial posts?
3. Among active cross-bloc commenters (5+ posts), is there an excess of accounts that are never claim-responsive?

## How the measurement works

1. **Pairs.** Each comment is paired with its post's caption (184,726 pairs on 1,177 posts that have both in-bloc and cross-bloc comments).
2. **Captions.** Each caption gets a post type, a yes/no label for whether it contains a claim, and a numbered list of its claims.
3. **Three nested questions** per pair (codebook in `codebook/codebook_v1.4.md`, in Hebrew):
   - `post`: is the comment directed at the post's content?
   - `A`: does it refer to the content of one of the listed claims?
   - `B`: does it give a reason for or against that claim? (`B` is the primary outcome.)
4. **Silver labels.** Gemini labelled 26,216 pairs on 178 posts with the same codebook (prompt in `codebook/prompt_v4.md`). These are used only to train classifiers.
5. **Gold labels.** The author labelled a validation set (155 pairs, of which 152 are used) and three test samples (587 pairs), drawn with known inclusion probabilities.
6. **Classifiers.** For each question, a logistic-regression classifier on TF-IDF features and a fine-tuned DictaBERT cross-encoder are compared with simple baselines. A rule fixed in advance decides which one labels the corpus.
7. **Estimation.** The within-post gap is estimated on the 153,247 pairs outside the training posts, with design-based supervised learning (Egami et al., 2023): the gold samples correct the bias that classifier errors would add.

## Repository layout

```
codebook/            codebook_v1.4.md (Hebrew annotation guide), prompt_v4.md (Gemini prompt)
data/
  pairs_meta.csv     analysis table without text: one row per caption-comment pair
  posts_meta.csv     one row per post, without the caption text
                     (scripts/get_data.py adds the texts and writes pairs.csv and posts.csv)
  captions.csv       post type, contains-claim label, claim list, and where each label came from
  funnel.csv         how the analysis table was filtered from the raw corpus
  bloc_map.json      page-to-bloc mapping and its alternative versions
  labels/
    author_labels.csv      gold labels (validation, test 1-3), final and before-corrections versions
    gemini/                Gemini labels: train_pool.jsonl (training), val.jsonl, test1-3.jsonl
  samples/           how each gold sample was drawn (inclusion probabilities), and test 1's exclusions
notebooks/
  reproduce.ipynb    the full analysis, from the labelled data to every table in the paper
  labelling/         the notebooks that produced the Gemini labels (reference; need an API key)
scripts/             get_data.py (adds the texts from ILElectionData), build_pairs.py (raw corpus -> analysis table),
                     draw_*.py (how each gold sample was drawn), text_numbers.py (a few numbers quoted in the text), placement_check.py (stricter placement of commenters)
docs/                data_dictionary.md, decisions.md (labelling process and deviations from the Methods)
results/             CSV outputs written by notebooks/reproduce.ipynb
```

## Reproducing the results

**In Google Colab (recommended).**
1. Open `notebooks/reproduce.ipynb` in Colab and choose a GPU runtime.
2. The first code cell clones this repository into `/content`. No path needs to be edited.
3. Optional: mount Google Drive and set the environment variables `CKPT_DIR` (DictaBERT checkpoints) and `OUT_DIR` (result tables) to Drive folders, so they are kept between sessions. If checkpoints with the expected file names are already there, training is skipped.
4. Run all cells. The setup cell first runs `scripts/get_data.py`, which clones ILElectionData (about 400 MB) and adds the comment and caption texts. A full run takes about 2.5 hours (about 1 hour with existing checkpoints). Tables are written to `results/`.

**Locally.** Python 3.10+, `pip install -r requirements.txt`, then `python -X utf8 scripts/get_data.py` (or pass the path of an ILElectionData copy you already have), a CUDA GPU for the DictaBERT parts, and run the notebook from the `notebooks/` folder. Without a GPU, set `USE_BERT = False` in the setup cell: the baselines, the TF-IDF classifier, DSL and all research questions still run, and the DictaBERT rows are left out.

**The saved run.** The notebook is stored with the outputs of the run behind the paper (26 December 2026). That run loaded DictaBERT checkpoints trained earlier on the same training pairs, so its log shows `loaded` and no training. Two folder names in the printed output were replaced by `<OUT_DIR>` and `<CKPT_DIR>`.

**Versions.** `results/environment.txt` records the package versions of the run behind the reported tables, and `requirements.txt` pins them.

**Randomness.** All sampling, splits, bootstraps and permutations use fixed seeds. DictaBERT training on a GPU is not bit-for-bit deterministic, so DictaBERT numbers can differ slightly between runs. The TF-IDF classifier, and every analysis built on it, reproduces exactly.

### Output files (`results/`)

| File | Content |
|---|---|
| `tfidf_grid.csv`, `learning_curve.csv` | TF-IDF grid search (grouped 5-fold CV) and learning curve |
| `test_metrics.csv` | PR-AUC (with bootstrap CI), F1, precision and recall for every model, outcome and test sample |
| `decision_rule.csv`, `decision.json` | the model-choice rule, and the predictor that labelled the corpus |
| `paired_differences.csv` | PR-AUC differences between predictors (against comment length, and with and without the caption), with intervals |
| `test_by_bloc.csv`, `test_seen_vs_unseen.csv` | precision and recall by comment type, and by whether the commenter wrote training comments |
| `leave_one_page_out.csv` | transfer to pages not seen in training |
| `kappa_gemini.csv` | agreement between the author and Gemini (κ with interval, precision, recall) |
| `corpus_predictions.csv` | scores, calibrated probabilities and yes/no labels for the 153,247 corpus pairs (22 MB; written by the notebook, not stored in the repository) |
| `rq1.csv` | RQ1: DSL estimates, naive estimates, each sample alone, robustness checks |
| `rq2.csv`, `rq2_descriptive.csv`, `rq2_rates_by_type.csv` | RQ2: interactions with post type, and rates by post type |
| `rq3.csv` | RQ3: never-responsive cross-bloc commenters, permutation test (within post, and within post and comment length) and formula, by activity band; the same tests for in-bloc commenters |
| `rq3_comment_length.csv`, `flagged_by_length.csv` | how long these commenters' comments are, and the share of comments predicted positive at each length |
| `errors_by_category.csv`, `errors_by_step.csv`, `errors_B.csv` | error analysis: by text category, and by the codebook condition a false positive fails |
| `explore_no_one.csv`, `explore_never_by_type.csv` | exploratory: comments directed at no one, and commenter features |
| `placement_check.csv` | written by `scripts/placement_check.py`: RQ1 with stricter placement of commenters (needs the raw comment files) |
| `text_numbers.csv` | written by `scripts/text_numbers.py`: numbers quoted in the text that no other table holds, such as median comment lengths |

## The data, and rebuilding the analysis table

No raw text is stored in this repository. `data/pairs_meta.csv` and `data/posts_meta.csv` hold the analysis table without texts, and `scripts/get_data.py` takes the texts from the public corpus by comment and post ID, cleaned the same way as when the table was built (checked: the result is identical to the table used in the paper).

`scripts/build_pairs.py` rebuilds `pairs.csv` and `posts.csv` from the ILElectionData corpus:

```
python -X utf8 scripts/build_pairs.py <ILElectionData/dataset> <salt_file> <output_dir>
```

Commenter IDs are stored only as salted hashes. The salt is not published, so a rebuild with another salt gives different `hashed_user` values but the same pairs, blocs and counts. `bloc_map.json` must sit next to the salt file. The `draw_*.py` scripts document how each gold sample was drawn; they were run against the author's working folders, so their paths must be adapted.

## Data source, privacy and license

The comments and captions come from **ILElectionData** (https://github.com/jschler/ILElectionData), released under GPL-3.0:

> Schler, J., Bonchek-Dokow, E., Vainstein, T., Gotam, M., & Teplitsky, M. (2020). Profiling astroturfing Facebook users during three contiguous Israeli election periods. In *2020 IEEE International Conference on Big Data* (pp. 4331–4340). https://doi.org/10.1109/BigData50022.2020.9378207

The files in `data/` are derived from that corpus and are distributed under the same license (`LICENSE`). They contain no comment or caption text (the claim lists in `captions.csv` are short summaries of the captions). Commenter IDs are salted hashes; no raw commenter ID or name is included. Page names are the public politicians' pages. Comments quoted in the paper are paraphrased.

## The LLM annotator

- **Model:** Google Gemini `gemini-3.8-flash`, through the Google GenAI API (`google-genai`).
- **Dates:** training pool labelled on 20 December 2026 (batch mode); test 1 on 19 December, test 2 on 21 December, test 3 on 24 December 2026 (synchronous calls).
- **Prompt:** `codebook/prompt_v4.md` (the codebook's pair-labelling part word for word). Up to 15 comments of one post per call, with the caption and its claim list.
- **Settings:** temperature 0, JSON output, at most 24,000 output tokens.
- **Other uses:** Gemini also drafted claim lists for the training and calibration captions, which the author checked.
- **Use of the labels:** training labels only (silver). Every evaluation and every estimate uses the author's gold labels. The notebooks that made the calls are in `notebooks/labelling/`.

## AI use in this project

- **Claude Opus 5.5 (Anthropic), through Claude Code:**
  - wrote and reviewed the code;
  - drafted claim lists for the test 2 and test 3 captions, which the author checked;
  - drafted the post types of the unlabelled captions, which are marked as unreviewed LLM drafts in `captions.csv`;
  - did the blind second reading of the gold labels described in `docs/decisions.md`;
  - drafted text for the paper.
- **The author:**
  - set the research questions and the design choices;
  - labelled every gold pair;
  - decided which proposals to accept.
- The numbers in the Results come from the saved outputs of `notebooks/reproduce.ipynb`, `scripts/text_numbers.py` and `scripts/placement_check.py`.

## Labelling process and deviations from the Methods

See `docs/decisions.md`. In short:
- The gold labels went through a correction pass and a blind second reading of uncertain rows. Both versions are kept: `final` is used for evaluation and estimation, and `before_corrections` for the reported agreement with Gemini.
- The model-choice rule for outcome B was evaluated once, on all three test samples together (decided before that run).
- Some robustness checks planned in the Methods (a looser commenter-placement threshold, fully rebuilt alternative page mappings, a logit model) were not run.

## Citation

Kuriansky, D. (2026). *Claim-responsiveness in cross-bloc Facebook discourse* [Seminar paper]. Holon Institute of Technology.
