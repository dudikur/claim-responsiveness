# Data dictionary

All files are UTF-8. Hebrew text is kept as in the source corpus.

## `data/pairs.csv`: one row per caption–comment pair (184,726 rows)

Stored without the `comment` column as `data/pairs_meta.csv`; `scripts/get_data.py` adds the texts.

| Column | Meaning |
|---|---|
| `pair_id` | pair identifier (`p000001` …) |
| `post_key` | post identifier used in this project (`P0001` …) |
| `Post_ID`, `Comment_ID` | identifiers from ILElectionData |
| `comment_date` | time of the comment |
| `page` | politician whose page the post is on |
| `page_bloc` | the page's bloc: `R` pro-Netanyahu, `C` anti-Netanyahu (see `bloc_map.json`, variant `v2_main`) |
| `hashed_user` | salted hash of the commenter ID (the salt is not published) |
| `user_bloc` | the commenter's bloc, from where they commented in the pre-window (at least 3 comments on mapped pages, at least 80% on one bloc's pages) |
| `cross` | 1 if the commenter's bloc differs from the page's bloc |
| `comment` | comment text |
| `n_words`, `long_band` | number of words; 1 if 10 words or more |
| `truncated` | 1 if Facebook cut the comment at "See More" |
| `dup_cluster`, `dup_cluster_size` | cluster of identical or near-identical comment texts, and its size |

## `data/posts.csv`: one row per post (1,177 rows)

Stored without the `caption` column as `data/posts_meta.csv`.

`post_key`, `Post_ID`, `page`, `page_bloc`, `post_date`, `n_comments`, `n_in` and `n_cross` (in-bloc and cross-bloc comments in the analysis table), `media_only` (caption is only a media placeholder), `cap_words`, `caption`.

## `data/captions.csv`: caption labels (1,177 rows)

| Column | Meaning |
|---|---|
| `post_type` | `policy`, `ceremonial`, `attack`, `campaign`, `other` |
| `contains_claim` | 1 if the caption contains a claim a comment could answer (labelled posts only) |
| `claims` | the numbered claim list (Hebrew; `ט1`, `ט2` … are claim numbers), labelled posts only |
| `sample` | which labelling set the post belongs to (`train`, `val`, `test`, `test2`, `test3`, calibration sets), if any |
| `type_source` | `author` (labelled by the author), `llm_draft_checked_by_author` (test 3 posts: drafted by an LLM and used by the author while labelling), `llm_draft` / `llm_draft_unsure` (LLM draft, not reviewed) |

## `data/labels/author_labels.csv`: gold labels

One row per labelled pair and version.

| Column | Meaning |
|---|---|
| `sample` | `val`, `test1`, `test2`, `test3` |
| `version` | `final` (used for evaluation and estimation) or `before_corrections` (used for the agreement with Gemini; see `decisions.md`) |
| `label_id` | label identifier within the sample (`V…`, `T…`, `S…`, `U…`) |
| `t_post_content`, `t_politician`, `t_other_politician`, `t_other_commenter`, `t_no_one` | targets (0/1; more than one may be 1) |
| `condA` | 1/0 if `t_post_content` is 1: refers to the content of a listed claim |
| `claim_no` | which claim(s), if `condA` is 1 |
| `condB` | 1/0 if `condA` is 1: gives a reason for or against the claim |
| `direction` | `for`, `against`, `unclear`, if `condA` is 1 |
| `unsure` | 1 if the author marked the row as uncertain |
| `pair_id` | link to `pairs.csv` |

Outcomes: `post` = `t_post_content`; `A` = `post` and `condA`; `B` = `A` and `condB`.

## `data/labels/gemini/*.jsonl`: Gemini labels

One JSON object per pair: `id` (= `pair_id`), `target` (list of `post`, `politician`, `other_politician`, `other_commenter`, `no_one`), `cond_a`, `claim_ids`, `claim_not_listed`, `cond_b`, `direction`, `unsure`, `error` (non-empty if the call failed). `train_pool.jsonl` holds the training labels. The test and validation files also contain other comments of the same posts, which were sent in the same call for context; analyses keep only the sampled pairs.

## `data/samples/*_key.csv`: how the gold samples were drawn

`label_id`, `pair_id`, the pair's descriptors, and for the test samples `p_post` (probability that the post was drawn), `p_within` (probability of the pair given its post), `p_select` = `p_post` × `p_within`, and `weight` = 1 / `p_select`. Test 1 and 2 also have `cell` (the stratum: in/cross × short/long). `test1_exclusions.csv` lists the posts, commenters and duplicate clusters of test 1, which were removed from every other set.
