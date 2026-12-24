"""One-time test on the sealed country.

    python code/build.py --with-holdout
    python code/final_exam.py

The exam was taken on 24 December 2026 with an earlier script. Its output is in
results/exam_nigeria_output.txt. This cleaned version has never been run on the sealed country: it is
checked on Botswana in tests/test_pipeline.py. A lock file stops a second run in the original project folder.
"""
from __future__ import annotations

import pandas as pd

from build import LOCK, RESULTS
from evaluate import score
from models import DATA, MAIN, MODELS, RULE, load_learning, outside_buffer, prepare

EXAM_MODELS = ("mean gain", RULE, "forest: N,P,K,manure", MAIN, "boosting: + location", "nearest places")


def take_exam(learning: pd.DataFrame, holdout: pd.DataFrame,
              drop_shared_datasets: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Learn more than 50 km away from the held-out country, then predict it. Returns predictions and scores."""
    assert not set(learning.country) & set(holdout.country), "held-out country found in the learning data"
    train = learning[outside_buffer(learning, holdout)]
    if drop_shared_datasets:
        train = train[~train.dataset_id.isin(holdout.dataset_id)]
    predictions = pd.DataFrame({k: MODELS[k](train, holdout) for k in EXAM_MODELS}, index=holdout.index)
    return predictions, pd.DataFrame(score(holdout, predictions, "sealed country"))


def main() -> None:
    if LOCK.exists():
        raise SystemExit("The exam has already been taken. See results/exam_nigeria_output.txt.")
    learning, holdout = load_learning(), prepare(pd.read_pickle(DATA / "holdout_pairs.pkl"))
    LOCK.write_text("opened once", encoding="utf8")
    scores = pd.concat([take_exam(learning, holdout, shared)[1].assign(shared_datasets_removed=shared) for shared in (False, True)])
    scores.round(1).to_csv(RESULTS / "exam_rerun.csv", index=False)
    print(scores.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
