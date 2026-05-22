"""Wine Quality Prediction - Análise e Modelagem

Este script carrega o dataset WineQT, realiza análise exploratória, agrupa as notas de qualidade,
constrói um pipeline de classificação com SMOTE e RandomForest, compara modelos e avalia o resultado final.
"""

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier


def load_dataset(path: Union[str, Path]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    return df


def summarize_data(df: pd.DataFrame) -> None:
    print("Dataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nQuality value counts:")
    print(df["quality"].value_counts().sort_index())


def plot_feature_distributions(df: pd.DataFrame, palette: dict) -> None:
    features = [col for col in df.columns if col != "quality"]
    for feature in features:
        plt.figure(figsize=(10, 5))
        sns.kdeplot(
            data=df,
            x=feature,
            hue="quality",
            fill=True,
            palette=palette,
            common_norm=False,
        )
        plt.title(f"Distribution of {feature.title()} by Quality", fontsize=16)
        plt.xlabel(feature.title())
        plt.ylabel("Density")
        plt.tight_layout()
        plt.show()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 10))
    correlation = df.corr()
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Correlation Matrix", fontsize=18)
    plt.tight_layout()
    plt.show()


def group_quality_labels(series: pd.Series) -> pd.Series:
    return series.apply(lambda q: 0 if q <= 5 else 1 if q == 6 else 2)


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=0
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.1765,
        stratify=y_train_val,
        random_state=0,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model_pipeline() -> ImbPipeline:
    classifier = RandomForestClassifier(
        max_depth=10, class_weight="balanced", random_state=0
    )
    return ImbPipeline([("smote", SMOTE(random_state=0)), ("classifier", classifier)])


def evaluate_model(model, X, y, title: str) -> None:
    predictions = model.predict(X)
    print(f"--- {title} ---")
    print(classification_report(y, predictions, zero_division=0))
    ConfusionMatrixDisplay.from_predictions(
        y, predictions, normalize="true", cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {title}")
    plt.tight_layout()
    plt.show()


def compare_algorithms(X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> dict:
    algorithms = {
        "RandomForest": RandomForestClassifier(
            max_depth=10, class_weight="balanced", random_state=0
        ),
        "ExtraTrees": ExtraTreesClassifier(class_weight="balanced", random_state=0),
        "GradientBoosting": GradientBoostingClassifier(random_state=0),
        "XGBoost": XGBClassifier(
            scale_pos_weight=1, use_label_encoder=False, eval_metric="mlogloss", random_state=0
        ),
    }
    results = {}

    for name, estimator in algorithms.items():
        pipeline = ImbPipeline(
            [("smote", SMOTE(random_state=0)), ("model", estimator)]
        )
        scores = cross_validate(
            pipeline, X, y, cv=cv, scoring=["recall_weighted", "accuracy"], n_jobs=-1
        )
        results[name] = {
            "recall_weighted_mean": np.mean(scores["test_recall_weighted"]),
            "accuracy_mean": np.mean(scores["test_accuracy"]),
        }
        print(
            f'\n{name} — Recall ponderado: {results[name]["recall_weighted_mean"]:.4f}, Acurácia: {results[name]["accuracy_mean"]:.4f}'
        )

    return results


def plot_feature_importance(model: SklearnPipeline, feature_names: list[str]) -> None:
    importances = model.named_steps["classifier"].feature_importances_
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x="importance", y="feature", data=importance_df, palette="viridis")
    plt.title("Feature Importance (Random Forest)", fontsize=18)
    plt.tight_layout()
    plt.show()


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    dataset_path = project_root / "data" / "WineQT.csv"
    df = load_dataset(dataset_path)
    summarize_data(df)

    color_palette = {
        3: "#00A8E8",
        4: "#2ECC71",
        5: "#F39C12",
        6: "#E74C3C",
        7: "#8E44AD",
        8: "#16A085",
    }

    plot_correlation_heatmap(df)
    plot_feature_distributions(df, color_palette)

    df["quality_group"] = group_quality_labels(df["quality"])
    print("\nGrouped quality distribution:")
    print(df["quality_group"].value_counts().sort_index())

    X = df.drop(columns=["quality", "quality_group"])
    y = df["quality_group"]

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print("\nTrain / Val / Test sizes:")
    print(f"X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    algorithm_results = compare_algorithms(X_train, y_train, cv)

    best_model_pipeline = build_model_pipeline()
    best_model_pipeline.fit(X_train, y_train)
    evaluate_model(best_model_pipeline, X_val, y_val, "Validation Set")

    evaluate_model(best_model_pipeline, X_test, y_test, "Test Set")
    plot_feature_importance(best_model_pipeline, X.columns.tolist())

    print("\nResumo final:")
    print(
        "O pipeline recomendado combina SMOTE com RandomForest balanceado e foi avaliado com recall ponderado para reduzir o viés de classes não balanceadas."
    )


if __name__ == "__main__":
    main()
