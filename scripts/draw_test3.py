"""Step 10: draw a third gold sample (test3) with (almost) equal weights, to cut the design effect of test 1 and 2.

Why: test 1 and test 2 sampled a fixed number of posts per bloc and a fixed number of pairs per post. A pair on a
post with thousands of comments then carries a huge weight, so 387 labelled pairs count like about 111.
Design here (self-weighting two-stage sample):
  Frame: the analysis set (posts outside the 178 Gemini-training posts), minus pairs already labelled
         (validation, test 1, test 2).
  Stage 1: in each page bloc, 25 posts drawn with probability proportional to their number of frame pairs
           (systematic PPS on a random order). A post whose expected hits exceed 1 is taken for certain.
  Stage 2: in each drawn post, a simple random sample of pairs: 4 per draw (a certain post gets
           round(100 * pairs / bloc pairs) pairs).
  So every frame pair in a bloc has the same inclusion probability, about 100 / (pairs in the bloc).
"""
import sys, json
import numpy as np, pandas as pd

SEED, POSTS_PER_BLOC, PER_POST = 20261223, 25, 4
B, OUT = sys.argv[1], sys.argv[2]
pairs = pd.read_csv(f'{B}/step1_pairs/pairs.csv', dtype={'Post_ID': str, 'Comment_ID': str})
posts = pd.read_csv(f'{B}/step1_pairs/posts.csv', dtype={'Post_ID': str})
train_ids = {json.loads(l)['id'] for l in open(f'{B}/step7_more_labels/gemini_v4_gemini-3.8-flash.jsonl', encoding='utf-8')}
train_posts = set(pairs.loc[pairs.pair_id.isin(train_ids), 'Post_ID'])
done = set()
for f in ('step3_test/test_key.csv', 'step9_test2/test2_key.csv', 'step6_train/val_key.csv'):
    done |= set(pd.read_csv(f'{B}/{f}', dtype=str).pair_id)
F = pairs[~pairs.Post_ID.isin(train_posts) & ~pairs.pair_id.isin(done)]
rng = np.random.default_rng(SEED)
rows = []
for bloc, g in F.groupby('page_bloc'):
    M_h = len(g); size = g.groupby('Post_ID').size().sort_index()
    target = POSTS_PER_BLOC * PER_POST                       # pairs wanted in this bloc
    cert = size[size * POSTS_PER_BLOC / M_h >= 1]            # certainty posts
    for pid, M_i in cert.items():
        m = int(round(target * M_i / M_h)); pp = g[g.Post_ID == pid]
        pick = pp.iloc[rng.choice(len(pp), m, replace=False)]
        rows.append(pick.assign(p_post=1.0, p_within=m / M_i))
    rest = size.drop(cert.index); n_rest = POSTS_PER_BLOC - int(sum(np.round(cert * POSTS_PER_BLOC / M_h)))
    order = rest.index[rng.permutation(len(rest))]; cum = rest[order].cumsum().to_numpy(); step = cum[-1] / n_rest
    hits = rng.uniform(0, step) + step * np.arange(n_rest); chosen = order[np.searchsorted(cum, hits, side='right')]
    assert len(set(chosen)) == n_rest
    for pid in chosen:
        pp = g[g.Post_ID == pid]; M_i = len(pp); m = min(PER_POST, M_i)
        pick = pp.iloc[rng.choice(M_i, m, replace=False)]
        rows.append(pick.assign(p_post=n_rest * M_i / rest.sum(), p_within=m / M_i))
T = pd.concat(rows, ignore_index=True); T['p_select'] = T.p_post * T.p_within; T['weight'] = 1 / T.p_select
T['label_id'] = ['U%03d' % i for i in rng.permutation(len(T)) + 1]; T = T.sort_values('label_id')
keep = ['label_id', 'pair_id', 'post_key', 'Post_ID', 'page', 'page_bloc', 'hashed_user', 'user_bloc', 'cross',
        'n_words', 'long_band', 'truncated', 'dup_cluster', 'p_post', 'p_within', 'p_select', 'weight']
T[keep].to_csv(f'{OUT}/test3_key.csv', index=False, encoding='utf-8-sig')
deff = len(T) * (T.weight ** 2).sum() / T.weight.sum() ** 2
log = ['# Third gold sample (test3): equal weights within each bloc', '',
       f'- Seed {SEED}; {POSTS_PER_BLOC} PPS draws per page bloc, {PER_POST} pairs per draw; frame = analysis-set pairs not yet labelled '
       f'({", ".join("%s %d" % kv for kv in F.page_bloc.value_counts().sort_index().items())} pairs).',
       f'- Posts drawn: {T.Post_ID.nunique()}; pairs: {len(T)}; by bloc: ' + ', '.join('%s %d' % kv for kv in T.page_bloc.value_counts().sort_index().items())
       + f'; cross-bloc pairs: {int(T.cross.sum())}.',
       f'- Weight range {T.weight.min():.0f}-{T.weight.max():.0f}; Kish design effect from weights {deff:.2f} (test 1: 2.85, test 2: 4.59).',
       '- Files: test3_key.csv (do not open while labelling), test3_to_label.xlsx (blind).']
open(f'{OUT}/test3_draw_log.md', 'w', encoding='utf-8').write('\n'.join(log) + '\n'); print('\n'.join(log))
