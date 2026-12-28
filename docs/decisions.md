# Labelling process, decisions and deviations from the Methods

This file records how the labels were produced and which choices were made after the Methods section was written, in the order they happened (December 2026). It exists so that a reader can judge each number in the paper.

## 1. Codebook and prompt

- The codebook went through versions 0 to 1.4 (`codebook/codebook_v1.4.md` is final). It was developed on calibration pairs that are not part of any evaluation set.
- Version 1.4 made three main changes:
  - a written-hook rule for the target question (a comment is directed at the post only if something written in it points to the post);
  - condition A defined as referring to the *content* of a listed claim, not only its topic or person, with an explicit rule that echoing a claim's content counts;
  - a list of what counts as a reason for condition B.
- The Methods planned to widen condition A for ceremonial posts. Version 1.4 applies one rule to all post types. For a ceremonial post the claim list names the event, person or message the post marks; a comment that repeats that content meets condition A, and a stock blessing that repeats none of it does not.
- The Gemini prompt (`codebook/prompt_v4.md`) contains the codebook's pair-labelling part word for word, and labels up to 15 comments of one post in one call.

### Agreement in the development rounds

Cohen's κ between the author and the LLM, by round. The rounds before the test samples were used to refine the codebook and the prompt.

| Round | Date | Pairs | Codebook / prompt | LLM | Post | A | B |
|---|---|---|---|---|---|---|---|
| Development | 12 Dec | 48 | 1.1 → 1.2 | – | 0.36 | – | 0.91 |
| Acceptance 1 | 13 Dec | 102 | 1.2 / v1 | Gemini 3.8 Flash | – | 0.55 | – |
| Acceptance 1 | 13 Dec | 102 | 1.2 / v1 | Gemini 4 Hydrogen | 0.67 | 0.59 | 0.64 |
| Acceptance 1 | 12 Dec | 102 | 1.2 / v1 | Claude Opus 5.5 | 0.65 | 0.63 | 0.74 |
| Acceptance 2 | 14 Dec | 102 | 1.3 / v2 | Gemini 3.8 Flash | 0.72 | 0.72 | 0.81 |
| Validation | 18 Dec | 155 | 1.3 / v2 | Gemini 3.8 Flash | 0.40–0.50 | 0.37–0.44 | 0.34–0.44 |
| Test 1 | 19 Dec | 196 | 1.3 / v3 | Gemini 3.8 Flash | – | – | 0.56 |
| Tests 1–3, before review | 19–24 Dec | 587 | 1.4 / v4 (final) | Gemini 3.8 Flash | 0.60 | 0.55 | 0.50 |

- Acceptance 2 was computed after the author completed his sheet on 14 December, when Gemini's labels for these pairs already existed. The author states that he did not look at Gemini's labels and did not change his answers because of them. Five rows carry a note that a missing field was filled in.
- The validation range is over two prompt formats (one pair per call, or several comments of a post per call).
- Pairs from the development and acceptance rounds are in no evaluation set.

## 2. Agreement threshold for the LLM

- The Methods planned a second human annotator on the acceptance pairs, with the LLM accepted if its agreement with the author was not lower than the two humans' agreement. No second annotator was available.
- The threshold used instead was κ ≥ 0.61 between Gemini and the author, "substantial" on Landis and Koch's scale. It was passed on the second acceptance round, on all three questions.
- It was not passed on the test samples: on the labels given before review, κ was 0.60 / 0.55 / 0.50 for post / A / B. Gemini's labels were used all the same, because they only train the classifiers and the RQ1 and RQ2 estimates are corrected with gold labels. RQ3 is not corrected.

## 3. Training labels

- The Methods planned 3,000 LLM-labelled training pairs. Gemini (gemini-3.8-flash, batch mode, temperature 0) labelled 26,216 pairs on 178 posts instead, for about 100 ILS. About 287 requests in the drawn pool were left unlabelled when the budget ran out.
- The 178 training posts are excluded from every analysis. The corpus analysed for the research questions is the 999 other posts (153,247 pairs).

## 4. Gold samples

| Sample | Pairs | Posts | Drawn | Design |
|---|---|---|---|---|
| Validation | 155 | 40 | with the original training draw | posts outside test 1; balanced by comment type |
| Test 1 | 196 | 50 | first, before any model was trained (seed 20261202) | 25 posts per page bloc; 4 pairs per post, one per cell (in-bloc / cross-bloc × under 10 / 10+ words) |
| Test 2 | 191 | 50 | after the training labels (seed 20261221) | same design as test 1, from posts outside the training posts and test 1 |
| Test 3 | 200 | 50 | after test 2 (seed 20261223) | posts drawn with probability proportional to their number of pairs, 4 pairs per post at random, so all pairs in a page bloc have the same inclusion probability |

- **Why test 2 and test 3.** After test 1, the confidence interval of the RQ1 estimate was about ±13 points. Test 2 was added to narrow it. Test 2's design gives very uneven weights: its 191 pairs are worth about 42 equally weighted pairs (Kish design effect 4.6; test 1: 2.9). Test 3 was therefore drawn with a self-weighting design (design effect 1.03).
- **Commenters seen in training.** Training excluded every post, commenter and duplicate text of test 1. Tests 2 and 3 were drawn later, so some of their commenters also wrote training comments. The DSL correction handles this: test 1 corrects only pairs whose commenter wrote no training comment, and tests 2 and 3 correct both kinds (cells of page bloc × seen).

## 5. Revisions of the gold labels

Each step is kept as a separate version of the labels.

1. **Codebook development (test 1, validation).** While the prompt was being developed, test 1 and validation labels were revised to codebook version 1.4. These passes were prompted by a diagnostic of disagreements between the author and Gemini on test 1, so test 1's agreement is not fully independent of Gemini.
2. **First second reading (test 2, 22 December).** An LLM agent (Claude Opus 5.5, Anthropic), blind to Gemini's labels and working from the codebook only, reviewed the rows the author had marked unsure. The author approved 26 of its proposals. 27 of the 28 resulting changes moved the author's labels toward Gemini's, so two LLM readings of the same codebook may have converged.
3. **Correction pass (test 1 and test 2, 24 December).** The author re-read all 387 pairs against the unchanged codebook, without access to Gemini's labels.
4. **Blind second reading (tests 1, 2 and 3, 24 December).** The same kind of agent reviewed the rows marked unsure and the rows with inconsistent fields. It was told to keep defensible labels and to propose changes in both directions. The author approved some of its proposals. Between the first labels and the final ones, at least one of the three outcome labels changed in 70 of the 587 pairs (13, 44 and 13 in tests 1, 2 and 3).
5. **Claim lists.** Two claim lists were corrected after test 3 was labelled, with the author's approval: a vote call was added as a separate claim to post P0245 (following the codebook's rule that a call to vote is a claim), and claim 2 of post P0623 was reworded without changing its meaning. The affected pairs in test 1 and test 3 were rechecked by the author.

**Which version is used where.**
- `final` labels are used for model evaluation and for the DSL estimates.
- `before_corrections` labels are used for the agreement with Gemini reported in the paper. For test 1 this is the version before step 3; for tests 2 and 3, the version before any second reading.
- RQ1 is also reported with the `before_corrections` labels (`rq1.csv`). B: −0.017 [−0.093, 0.059], against −0.026 [−0.099, 0.048] with the final labels.

## 6. Model choice

- The Methods rule: the cross-encoder labels the corpus only if it beats the strongest baseline on the test set, with a bootstrap 95% interval of the PR-AUC difference that excludes zero.
- DictaBERT was trained for A and B. For `post` only the TF-IDF classifier and the baselines were compared, to save GPU time.
- After test 3 was added, and before the final run, it was decided that the rule would be evaluated once, on all three test samples together, and not changed again. Earlier development runs had scored test 1 alone and then tests 1 and 2 together; both led to the same choice for A and for B. Result:
  - for A, DictaBERT labels the corpus;
  - for B, DictaBERT's advantage over the TF-IDF classifier was +0.12 PR-AUC with an interval of [−0.004, 0.215], so the TF-IDF classifier labels the corpus and DictaBERT is reported as a sensitivity analysis.
- The bootstrap was corrected on 25 December: three posts are in two test samples, and their pairs were counted twice in a resample. The interval above was [−0.005, 0.204] before the correction; no choice changed.
- DictaBERT's hyperparameter search was small: two learning rates and the better of two epochs, chosen on the silver development set.

## 7. Analysis choices made after the Methods

- **Outcome as a probability.** DSL uses the classifier's calibrated probability (isotonic regression on the validation labels). The yes/no version at the validation threshold is reported alongside.
- **Correction cells and pooling.** The Hajek scale is computed per page bloc × seen cell (section 4). The gold samples are pooled by averaging their correction terms in each cell, weighted by each sample's effective number of gold pairs.
- **All posts in the main analysis.** The Methods planned to fit RQ1 on posts whose caption contains a claim, as labelled by a human. Claim labels exist only for the labelled posts, so the main analysis uses all 999 posts. The claim-posts-only estimate is reported as a robustness check.
- **Post types for RQ2.** Author labels cover the sampled posts. The other posts have LLM-drafted types that the author has not reviewed. RQ2 is reported with all types, without the drafts marked unsure, and with author types only.
- **Types and claim flags of the test-3 posts.** For the 47 test-3 posts without an author caption label, an LLM drafted the post type, the claim flag and the claim list, and the author checked these drafts when labelling test 3 (`type_source = llm_draft_checked_by_author` in `data/captions.csv`). An earlier development run still used the unchecked type drafts for these posts and treated them as having no claim; against it, 5 post types and 41 claim flags differ, which shifts the RQ2 estimates and the claim-posts-only check slightly.
- **RQ2 caption-length bands.** The planned matching by caption-length quartile within page was dropped. The post fixed effects hold the caption constant within each comparison of blocs, but the difference between post types is not matched on page or caption length; the paper states this as a limit.
- **Narrower condition A for ceremonial posts.** Added on 25 December, after the results were known, in answer to the lecturer's comment. Three list items matched by gold comments were candidates, and the author classified them: a blessing asking for protection of soldiers (P0030) is a claim, a welcome to a newborn (P1092) is a greeting, and longing for a deceased person (P0101) is borderline. Dropping the greeting removes 2 gold positives for A, and dropping the borderline item as well removes 4; neither removes any for B. The difference between post types stays at 4.2 pp for B and becomes 2.9 or 5.0 pp for A (3.0 as coded). The classifier was not retrained.
- **Checks added after an internal review on 25 December, with the results known.** (1) The RQ3 tests on in-bloc comments: 1,934 of 6,294 commenters have no comment predicted claim-responsive, against 943 expected, so the excess is not specific to cross-bloc commenting. (2) RQ1 without Netanyahu's page and without Gantz's page. (3) Design-weighted shares, with intervals, for the "no one" target.
- **Placement threshold.** The Methods planned 70/30 and 90/10. The 90/10 check was run on 27 December, after the main results were known, with the same gold labels and saved predictions (`scripts/placement_check.py`, `results/placement_check.csv`): B −0.020 [−0.120, 0.080]. The 95/5 and 100/0 rows are exploratory and rest on 5 and 4 claim-responsive cross-bloc gold pairs. 70/30 was not run, because it adds commenters who have no gold labels.
- **RQ3 benchmark.** The Methods planned the formula benchmark (about 89 expected). The within-post permutation test (about 86 expected) was added later and used as the main benchmark; both lead to the same conclusion.
- **Classifier choice and label version.** For B, the DictaBERT minus TF-IDF difference is 0.119 [−0.004, 0.215] on the final labels and 0.193 [0.059, 0.284] on the labels before corrections, where the rule would have chosen DictaBERT. 21 of the 23 changed B labels moved to Gemini's answer. The rule was applied to the final labels and was not changed.
- **Overlap between validation and test.** One post (P0907) was drawn into both the validation set and test 2. The notebook removes it from the validation set, which leaves 152 pairs on 39 posts. 99 of the original 155 validation pairs share a commenter or duplicate text with the training pool.
- **No-classifier version of RQ1.** `RQ1_B_gold_labels_only` in `rq1.csv` replaces the classifier with a constant, so only the gold labels count: −0.043 [−0.106, 0.020]. The classifier does not narrow the interval. Added after the results were known.
- **Comment length in RQ3.** A check added after the results were known shuffles the predicted labels within post and comment-length band. The expected number of never-responsive commenters rises from 86 to 162 (observed: 187), so most of the excess reflects very short comments. With DictaBERT's predictions the observed count (359) does not exceed the 95th percentile of this check (359).
- **Comparison with comment length.** `paired_differences.csv` compares each classifier with comment length alone. For B, neither classifier is clearly better than length.
- **Rates by post type, and the "no one" target.** Both are exploratory and were not planned in advance.

## 8. Planned in the Methods but not run

- A looser commenter-placement threshold (70/30): it adds commenters who have no gold labels. The stricter threshold (90/10) was run; see "Placement threshold" above.
- The three alternative page mappings, rebuilt in full. Two subset versions were run instead, with commenter placement unchanged: core pages only, and without Itamar Ben-Gvir's page.
- A logit model in place of the linear probability model.
- A second human annotator (section 2).
- The sentence-embedding baseline uses multilingual-e5 cosine similarity, not mean-pooled DictaBERT embeddings with logistic regression.
