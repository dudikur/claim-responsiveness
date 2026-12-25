"""Step 6: draw the validation set (gold, author) and the training set (silver, LLM).

Run:  python -X utf8 draw_train.py [A4_DIR]
Frame: pairs outside the test groups (post, commenter, duplicate cluster), outside the calibration posts and the
codebook-development posts; media-only captions excluded.
  Validation: 40 posts (20 per page bloc), 4 pairs per post (in/cross x short/long, as in the test set) = about 160 pairs.
  Training:   110 posts (55 per page bloc) outside validation; pairs sharing a commenter or duplicate cluster with
              validation removed; up to N_TRAIN pairs, half in-bloc and half cross-bloc where possible,
              comments of 10+ words drawn at twice the rate of shorter ones; at most 30 in-bloc and 30 cross-bloc pairs per post, so no single post dominates.
Writes to A4_DIR/step6_train: train_val_posts.csv, val_key.csv, val_to_label.xlsx (blind), train_to_label.csv, log.
"""
import os
import sys

import numpy as np
import pandas as pd

SEED = 20261213
N_VAL_POSTS, N_TRAIN_POSTS, N_TRAIN = 20, 55, 3000
A4 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(A4, "step6_train")
sys.path.insert(0, os.path.join(A4, "step3_test"))
from draw_test import write_label_file


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pairs = pd.read_csv(os.path.join(A4, "step1_pairs", "pairs.csv"), dtype={"Post_ID": str, "Comment_ID": str})
    posts = pd.read_csv(os.path.join(A4, "step1_pairs", "posts.csv"), dtype={"Post_ID": str})
    ex = pd.read_csv(os.path.join(A4, "step3_test", "test_exclusions.csv"), dtype=str)
    cal = pd.read_csv(os.path.join(A4, "step4_calibration", "calibration_key.csv"), dtype={"Post_ID": str})
    dev_ids = set(pd.read_csv(os.path.join(A4, "step4_calibration", "dev_posts.csv"), dtype=str)["post_id"]) \
        if os.path.exists(os.path.join(A4, "step4_calibration", "dev_posts.csv")) else set()
    bad = (pairs.Post_ID.isin(set(ex.loc[ex.kind == "post", "value"])) | pairs.hashed_user.isin(set(ex.loc[ex.kind == "hashed_user", "value"]))
           | pairs.dup_cluster.astype(str).isin(set(ex.loc[ex.kind == "dup_cluster", "value"]))
           | pairs.Post_ID.isin(set(cal.Post_ID)) | pairs.Post_ID.isin(dev_ids))
    frame = pairs[~bad].copy()
    pc = frame.groupby("Post_ID").cross.agg(["size", "sum"])
    ok = pc[(pc["sum"] >= 1) & (pc["sum"] < pc["size"])].index
    elig = posts[posts.Post_ID.isin(ok) & (posts.media_only == 0)]

    # validation posts and pairs (4 per post, one per cell; same layout as the test set)
    vrows, vposts = [], []
    for bloc, g in elig.groupby("page_bloc"):
        order = g.sort_values("post_key").iloc[rng.permutation(len(g))]
        for r in order.itertuples():
            if sum(p == bloc for p in [x[1] for x in vposts]) == N_VAL_POSTS:
                break
            pp = frame[frame.Post_ID == r.Post_ID]
            picks = []
            for cross, band in ((0, 1), (0, 0), (1, 1), (1, 0)):
                c = pp[(pp.cross == cross) & ~pp.pair_id.isin([p["pair_id"] for p in picks])]
                if (c.long_band == band).any():
                    c = c[c.long_band == band]
                if len(c):
                    picks.append(c.iloc[rng.integers(len(c))].to_dict())
            vrows += picks
            vposts.append((r.Post_ID, bloc))
    V = pd.DataFrame(vrows).merge(posts[["Post_ID", "caption"]], on="Post_ID", how="left")
    V["label_id"] = ["V%03d" % i for i in rng.permutation(len(V)) + 1]
    V = V.sort_values("label_id")

    # training posts: outside validation posts, commenters and duplicate clusters
    vp = {p for p, _ in vposts}
    tframe = frame[~frame.Post_ID.isin(vp) & ~frame.hashed_user.isin(set(V.hashed_user)) & ~frame.dup_cluster.isin(set(V.dup_cluster))]
    telig = elig[~elig.Post_ID.isin(vp) & elig.Post_ID.isin(set(tframe.Post_ID))]
    tposts = []
    for bloc, g in telig.groupby("page_bloc"):
        idx = rng.choice(len(g), size=min(N_TRAIN_POSTS, len(g)), replace=False)
        tposts += list(g.iloc[idx].Post_ID)
    T = tframe[tframe.Post_ID.isin(tposts)].copy()
    T = T.sample(frac=1, random_state=SEED)
    T = T[T.groupby(["Post_ID", "cross"]).cumcount() < 30]  # at most 30 in-bloc and 30 cross-bloc pairs per post
    T["w"] = np.where(T.long_band == 1, 2.0, 1.0)
    picks = []
    for cross in (0, 1):
        c = T[T.cross == cross]
        k = min(N_TRAIN // 2, len(c))
        key = rng.random(len(c)) ** (1 / c["w"].to_numpy())  # weighted sampling without replacement (Efraimidis-Spirakis)
        picks.append(c.iloc[np.argsort(-key)[:k]])
    T = pd.concat(picks)
    if len(T) < N_TRAIN:  # top up from the larger group
        rest = tframe[tframe.Post_ID.isin(tposts) & ~tframe.pair_id.isin(T.pair_id)]
        rest = rest[rest.groupby("Post_ID").cumcount() < 60]
        T = pd.concat([T, rest.sample(min(N_TRAIN - len(T), len(rest)), random_state=SEED)])
    T = T.merge(posts[["Post_ID", "caption"]], on="Post_ID", how="left").sort_values("pair_id")

    P = pd.concat([pd.DataFrame({"Post_ID": list(vp), "set": "val"}), pd.DataFrame({"Post_ID": tposts, "set": "train"})]) \
        .merge(posts[["Post_ID", "post_key", "page", "page_bloc"]], on="Post_ID").sort_values(["set", "post_key"])
    P.to_csv(os.path.join(OUT, "train_val_posts.csv"), index=False, encoding="utf-8-sig")
    V[["label_id", "pair_id", "post_key", "Post_ID", "page", "page_bloc", "hashed_user", "user_bloc", "cross", "n_words",
       "long_band", "truncated", "dup_cluster"]].to_csv(os.path.join(OUT, "val_key.csv"), index=False, encoding="utf-8-sig")
    write_label_file(V, os.path.join(OUT, "val_to_label.xlsx"))
    T[["pair_id", "post_key", "Post_ID", "page", "page_bloc", "cross", "n_words", "long_band", "truncated", "caption", "comment"]] \
        .assign(claims="").to_csv(os.path.join(OUT, "train_to_label.csv"), index=False, encoding="utf-8-sig")
    log = ["# Training and validation draw", "", "- Seed %d. Frame excludes test groups, calibration posts and media-only captions." % SEED,
           "- Validation: %d posts, %d pairs; in-bloc %d, cross-bloc %d." % (len(vp), len(V), (V.cross == 0).sum(), V.cross.sum()),
           "- Training: %d posts, %d pairs; in-bloc %d, cross-bloc %d; 10+ words %d." % (len(tposts), len(T), (T.cross == 0).sum(), T.cross.sum(), T.long_band.sum()),
           "- Training shares no post, commenter or duplicate cluster with validation or test."]
    open(os.path.join(OUT, "train_draw_log.md"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
