"""Step 9: draw a second, independent gold test sample (test2), same design as the first.

Frame: the analysis set of models v5 = every post NOT used for Gemini training labels (178 posts),
minus the 50 posts of the first test sample. Same two-stage design as draw_test.py:
  Stage 1: 25 posts per page bloc, simple random sample within bloc.
  Stage 2: in each drawn post, 4 pairs: one per cell (in-bloc / cross-bloc x under 10 / 10+ words);
           an empty cell is replaced by the other length band of the same comment type.
  p_select = P(post) x P(pair | post), recorded per pair.
The two test samples are independent draws from (almost) the same frame; DSL is computed on each and
combined by inverse-variance weighting, and agreement (kappa) is reported on each and on both together.
"""
import os, sys, json
import numpy as np, pandas as pd

SEED = 20261221
POSTS_PER_BLOC = 25
B = sys.argv[1]            # assignment4 folder
OUT = sys.argv[2]

pairs = pd.read_csv(f'{B}/step1_pairs/pairs.csv', dtype={'Post_ID': str, 'Comment_ID': str})
posts = pd.read_csv(f'{B}/step1_pairs/posts.csv', dtype={'Post_ID': str})
key1 = pd.read_csv(f'{B}/step3_test/test_key.csv', dtype={'Post_ID': str})
train_ids = {json.loads(l)['id'] for l in open(f'{B}/step7_more_labels/gemini_v4_gemini-3.8-flash.jsonl', encoding='utf-8')}
train_posts = set(pairs.loc[pairs.pair_id.isin(train_ids), 'Post_ID'])
frame = posts[~posts.Post_ID.isin(train_posts | set(key1.Post_ID)) & posts.Post_ID.isin(set(pairs.Post_ID))]

rng = np.random.default_rng(SEED)
drawn = []
for bloc, g in frame.groupby('page_bloc'):
    g = g.sort_values('post_key'); idx = rng.choice(len(g), size=POSTS_PER_BLOC, replace=False)
    d = g.iloc[np.sort(idx)].copy(); d['p_post'] = POSTS_PER_BLOC / len(g); drawn.append(d)
tp = pd.concat(drawn)
rows = []
for r in tp.itertuples():
    pp = pairs[pairs.Post_ID == r.Post_ID].sort_values('pair_id')
    for cross in (0, 1):
        cp = pp[pp.cross == cross]; cells = {band: cp[cp.long_band == band] for band in (0, 1)}
        for band in (1, 0):
            cell, used = cells[band], band
            if len(cell) == 0: used = 1 - band; cell = cells[used]
            taken = [x['pair_id'] for x in rows if x['Post_ID'] == r.Post_ID]; cell = cell[~cell.pair_id.isin(taken)]
            if len(cell) == 0: continue
            pick = cell.iloc[rng.integers(len(cell))]
            k = 2 if len(cells[1 - used]) == 0 else 1
            rows.append(dict(pick, cell='%s_%s' % ('cross' if cross else 'in', 'long' if used else 'short'),
                             p_post=r.p_post, p_within=min(1.0, k / len(cells[used])) if len(cells[used]) else 1.0))
T = pd.DataFrame(rows); T['p_select'] = T.p_post * T.p_within; T['weight'] = 1 / T.p_select
T['label_id'] = ['S%03d' % i for i in rng.permutation(len(T)) + 1]; T = T.sort_values('label_id')
keep = ['label_id', 'pair_id', 'post_key', 'Post_ID', 'page', 'page_bloc', 'hashed_user', 'user_bloc', 'cross', 'cell',
        'n_words', 'long_band', 'truncated', 'dup_cluster', 'p_post', 'p_within', 'p_select', 'weight']
T[keep].to_csv(f'{OUT}/test2_key.csv', index=False, encoding='utf-8-sig')
T.merge(posts[['Post_ID', 'caption']], on='Post_ID')[['label_id', 'post_key', 'page', 'caption', 'comment']].to_pickle(f'{OUT}/_t2_blind.pkl')
log = ['# Second test sample (test2)', '',
       f'- Seed {SEED}; {POSTS_PER_BLOC} posts per page bloc; frame = posts outside the 178 training posts and the 50 first-test posts '
       f'({", ".join("%s %d" % kv for kv in frame.page_bloc.value_counts().sort_index().items())}).',
       f'- Posts drawn: {tp.Post_ID.nunique()}; pairs drawn: {len(T)}; by cell: ' + ', '.join('%s %d' % kv for kv in T.cell.value_counts().sort_index().items()) + '.',
       '- Same two-stage design as the first test sample (draw_test.py). The 10 codebook-development posts were not removed from this frame, because their list (pilot_posts.csv) was not found.',
       '- Files: test2_key.csv (do not open while labelling), test2_to_label.xlsx (blind).']
open(f'{OUT}/test2_draw_log.md', 'w', encoding='utf-8').write('\n'.join(log) + '\n'); print('\n'.join(log))
