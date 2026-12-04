import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRanker

from qmarker_ranking import average_precision, load_data, preprocess_data, recall_at_k


def compare_original_metrics(X, y, groups, features, output_csv):
    methods = {
        "Key_Sum": None,
        "LambdaMART 5": features[:5],
        "LambdaMART 23": [f for f in features if f not in {"Key_Sum", "Dist_to_Perfect"}],
        "LambdaMART 22": [f for f in features if f not in {"Key_Sum", "Key_Mean", "Dist_to_Perfect"}],
        "LambdaMART 25": features,
    }
    folds = []
    for fold, (train, test) in enumerate(GroupKFold(n_splits=8).split(X, y, groups), 1):
        counts = groups.iloc[train].value_counts(sort=False).reindex(groups.iloc[train].unique()).to_numpy()
        xt, yt, gt = X.iloc[test], y.iloc[test], groups.iloc[test]
        for method, cols in methods.items():
            if cols is None:
                scores = xt["Key_Sum"].to_numpy()
            else:
                ranker = XGBRanker(
                    objective="rank:ndcg", eval_metric="ndcg@5", learning_rate=0.03,
                    max_depth=6, n_estimators=500, subsample=0.8, colsample_bytree=0.8,
                    random_state=42,
                )
                ranker.fit(X.iloc[train][cols], y.iloc[train], group=counts)
                scores = ranker.predict(xt[cols])
            for material in gt.unique():
                mask = (gt == material).to_numpy()
                labels, pred = yt.iloc[mask], scores[mask]
                folds.append({
                    "Fold": fold, "Method": method, "Material": material,
                    "NDCG@5": ndcg_score([labels], [pred], k=5),
                    "MAP@5": average_precision(labels, pred, k=5),
                    "Recall@5": recall_at_k(labels, pred, k=5),
                    "Hits": int(labels.iloc[np.argsort(-pred)[:5]].sum()),
                })
    df = pd.DataFrame(folds)
    metrics = ["NDCG@5", "MAP@5", "Recall@5"]
    print(df.groupby(["Method", "Fold"])[metrics].mean().groupby(level=0).agg(["mean", "std"]).to_string())
    df.to_csv(output_csv, index=False)
    print("Hits for each method:", df.groupby("Method")["Hits"].sum().to_dict())
    wide = df.pivot(index="Material", columns="Method", values="NDCG@5")
    for method in ("LambdaMART 25", "LambdaMART 22"):
        delta = wide[method] - wide["Key_Sum"]
        print(method, "vs sum group macro and wins/ties/losses:",
              wide[method].mean(), wide["Key_Sum"].mean(),
              (delta > 1e-9).sum(), (abs(delta) <= 1e-9).sum(), (delta < -1e-9).sum())


def main():
    parser = argparse.ArgumentParser(description="Run the equal-weight baseline and feature ablations.")
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("--output-csv", type=Path, default=Path("benchmark_by_material.csv"))
    args = parser.parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    X, y, groups, _, features = preprocess_data(load_data(args.training_dir))
    compare_original_metrics(X, y, groups, features, args.output_csv)


if __name__ == "__main__":
    main()
