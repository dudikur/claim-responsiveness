"""RQ1 with stricter placement of commenters in blocs (90/10 planned in the Methods; 95/5 and 100/0 exploratory).

A stricter threshold keeps a subset of the commenters placed at 80/20, so the same gold labels and saved predictions are used and no classifier is rerun.
Needs the raw comment files of the pre-window (ILElectionData, September 2019 to January 2020) and the notebook's corpus_predictions.csv.
Commenter IDs are used in memory only and are never printed or written.

  python -X utf8 scripts/placement_check.py <folder with comments_2019_09_part1.zip ...> <corpus_predictions.csv>
"""
import json, os, re, sys, zipfile
import numpy as np, pandas as pd

RAW, PREDICTIONS = sys.argv[1:3]
STAGES = ['post', 'A', 'B']
code = '\n'.join(''.join(c['source']) for c in json.load(open('notebooks/reproduce.ipynb', encoding='utf-8'))['cells'] if c['cell_type'] == 'code')
exec(code[code.index('def fe_ols('):code.index('def gold_table(')])                 # the notebook's own estimator, unchanged
exec(code[code.index('def corrections('):code.index('\nres = {}')])

labels = pd.read_csv('data/labels/author_labels.csv').query("version == 'final'"); GOLD = {}
for s in ('test1', 'test2', 'test3'):
    t = pd.read_csv(f'data/samples/{s}_key.csv', encoding='utf-8-sig')[['label_id', 'pair_id', 'p_select']].merge(labels[labels['sample'] == s].drop(columns='pair_id'), on='label_id', validate='1:1')
    post = t.t_post_content.eq(1); A = post & t.condA.eq(1); B = A & t.condB.eq(1)
    GOLD[s] = t[['pair_id', 'p_select']].assign(gold_post=post.astype(float), gold_A=A.astype(float), gold_B=B.astype(float))
meta = pd.read_csv('data/pairs_meta.csv', encoding='utf-8-sig', dtype={'Post_ID': str, 'Comment_ID': str})
S = pd.read_csv(PREDICTIONS, encoding='utf-8-sig').drop(columns='Post_ID').merge(meta, on='pair_id', validate='1:1')
train = {json.loads(l)['id'] for l in open('data/labels/gemini/train_pool.jsonl', encoding='utf-8')}; G = meta[meta.pair_id.isin(train)]
S['seen'] = (S.hashed_user.isin(set(G.hashed_user)) | S.dup_cluster.isin(set(G.dup_cluster))).astype(int)

# each commenter's share of pre-window comments on right-bloc pages, as in build_pairs.py
src = open('scripts/build_pairs.py', encoding='utf-8').read(); exec(src[src.index('def variant_map'):src.index('def load_comments')])
bloc = variant_map(json.load(open('data/bloc_map.json', encoding='utf-8')), 'v2_main'); parts = []
for z in sorted(f for f in os.listdir(RAW) if re.match(r'comments_(2019_(09|1\d)|2020_0[123]).*\.zip$', f)):
    with zipfile.ZipFile(os.path.join(RAW, z)) as zf:
        parts += [pd.read_csv(zf.open(n), dtype=str, usecols=['Date', 'PageName', 'Comment_ID', 'Publisher_ID', 'Data']) for n in zf.namelist() if n.lower().endswith('.csv') and '__MACOSX' not in n]
C = pd.concat(parts, ignore_index=True).drop_duplicates('Comment_ID')
C['dt'] = pd.to_datetime(C.Date, format='%b %d, %Y @ %H:%M:%S.%f', errors='coerce'); C['Data'] = C.Data.fillna('').str.strip()
U = C[C.dt.between('2019-09-01', '2020-02-01', inclusive='left') & ~C.Data.isin(['', 'No Text']) & (C.Data.str.count(r'[\w\u0590-\u05FF]+') >= 1) & C.Publisher_ID.notna()]
P = U.assign(b=U.PageName.map(bloc)).dropna(subset=['b']); n = P.groupby(['Publisher_ID', 'b']).size().unstack(fill_value=0); right = n.R / (n.R + n.C)
r = S.Comment_ID.map(C.set_index('Comment_ID').Publisher_ID).map(right); S['own'] = np.where(S.user_bloc == 'R', r, 1 - r)
assert S.own.notna().all() and S.own.min() >= 0.8, 'the recomputed shares do not match the stored placement'

gold = pd.concat(GOLD.values()); rows = []
for name, d in [('80/20 (main)', S), ('90/10', S[S.own >= .9]), ('95/5 (exploratory)', S[S.own >= .95]), ('100/0 (exploratory)', S[S.own >= 1])]:
    g = d.groupby('Post_ID').cross.transform('mean'); d = d[(g > 0) & (g < 1)]                 # posts that still have comments from both blocs
    gg = gold.merge(d[['pair_id', 'cross']], on='pair_id')
    for k in ('B', 'A', 'Balt'):
        e = rq1(d, k).iloc[0]
        rows.append(dict(placement=name, outcome=k, coef=e.coef, ci_low=e.ci_low, ci_high=e.ci_high, comments=len(d), posts=d.Post_ID.nunique(), gold_pairs=len(gg), gold_cross_bloc_B=int((gg.cross.eq(1) & gg.gold_B.eq(1)).sum())))
out = pd.DataFrame(rows); out.to_csv('results/placement_check.csv', index=False); print(out.round(4).to_string())
