"""Run Assignment 2 and export evidence and predictions."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from starter import (
    PCA_DIM, SEED, classification_error, pair_for, pixels, read_data,
    save_gray, write_test_predictions,
)


def forest_votes(model, features):
    # 每棵树投一张类别票。51 棵树的二分类投票不会平票。
    tree_predictions = np.stack([tree.predict(features) for tree in model.estimators_])
    return np.count_nonzero(tree_predictions == 1, axis=0)


def predict_labels(model, features):
    if isinstance(model, RandomForestClassifier):
        votes_for_one = forest_votes(model, features)
        return (votes_for_one > len(model.estimators_) // 2).astype(int)

    return model.predict(features)

# 统一设置逻辑回归、决策树和随机森林算法
def make_models():
    tree_settings = {
        "criterion": "entropy",
        "max_depth": 7,
        "min_samples_leaf": 4,
        "random_state": SEED,
    }
    return {
        "Logistic regression": LogisticRegression(
            penalty="l2", C=1.0, max_iter=1000, solver="lbfgs", random_state=SEED
        ),
        "Decision tree": DecisionTreeClassifier(**tree_settings),
        "Random forest": RandomForestClassifier(
            n_estimators=51, max_features="sqrt", bootstrap=True, **tree_settings
        ),
    }

# 对比随机森林，找出一个PCA之后由错变对的图，重构出图像，作为对比
def reconstruction(output, val, x_val, x_val_pca, pca, models):
    raw_forest = models["raw", "Random forest"]
    pca_forest = models["pca", "Random forest"]
    raw_predictions = predict_labels(raw_forest, x_val)
    pca_predictions = predict_labels(pca_forest, x_val_pca)
    labels = val["labels"]
    # 展示验证集中首个降维前分错、降维后分对的森林样本。
    corrected = np.flatnonzero((raw_predictions != labels) & (pca_predictions == labels))
    index = int(corrected[0]) if len(corrected) else 0
    
    original = val["images"][index]
    reconstructed = pca.inverse_transform(x_val_pca[index:index + 1]).reshape(original.shape)
    
    save_gray(original, output / "validation_original.png")
    save_gray(reconstructed, output / "validation_pca.png")
    print(f"Reconstruction: {val['ids'][index]}, label={labels[index]}")
    for feature_key, model, features, predictions in [
        ("raw", raw_forest, x_val, raw_predictions),
        ("pca", pca_forest, x_val_pca, pca_predictions),
    ]:
        votes_one = int(forest_votes(model, features[index:index + 1])[0])
        votes_zero = len(model.estimators_) - votes_one
        print(f"  {feature_key}: pred={predictions[index]}, votes(0,1)=({votes_zero},{votes_one})")


def personal(output, code, pca, models):
    entry = pair_for(code)
    index = int(np.flatnonzero(entry["changes"] == "brightness")[0])
    images = entry["images"][index]
    raw = pixels(images)
    label = entry["labels"][index]
    print(f"Personal: {entry['codes']}, brightness pair, label={label}")
    for sample_id, image in zip(entry["ids"][index], images):
        save_gray(image, output / f"{sample_id}.png")

    # 同一分类器比较两种输入，输出两图的类别与类别 1 的概率。
    for feature_key, features in [("raw", raw), ("pca", pca.transform(raw))]:
        model = models[feature_key, "Logistic regression"]
        predictions = predict_labels(model, features)
        class_one = int(np.flatnonzero(model.classes_ == 1)[0])
        probabilities = model.predict_proba(features)[:, class_one]
        for sample_id, prediction, probability in zip(entry["ids"][index], predictions, probabilities):
            print(f"  {sample_id} {feature_key}: pred={prediction}, P(1)={probability:.6f}")


def main():
    # 读取命令，识别参数
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="P106", help="Assigned personal code (default: P106)")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # 初始化读取图像数据和标签
    train = read_data("train.npz")
    val = read_data("val.npz")

    x_train = pixels(train["images"])
    x_val = pixels(val["images"])
    y_train = train["labels"]
    y_val = val["labels"]

    # 降维规则从训练像素学习，验证集使用同一个 PCA
    pca = PCA(n_components=PCA_DIM, svd_solver="full")
    x_train_pca = pca.fit_transform(x_train)
    x_val_pca = pca.transform(x_val)

    models = {}
    val_errors: dict[tuple[str, str], int] = {}
    print(f"{'Features':<12} {'Classifier':<22} {'Train error':<20} Val error")
    # 分别用原始像素和PCA处理之后16维数据进行训练
    for feature_key, feature_name, train_data, val_data in [
        ("raw", "Raw (256)", x_train, x_val),
        ("pca", f"PCA ({PCA_DIM})", x_train_pca, x_val_pca),
    ]:
        # 分别用三个不同模型训练
        for model_name, model in make_models().items():
            model.fit(train_data, y_train)

            train_mistakes, train_rate = classification_error(
                y_train, predict_labels(model, train_data)
            )
            val_mistakes, val_rate = classification_error(
                y_val, predict_labels(model, val_data)
            )

            models[feature_key, model_name] = model
            val_errors[feature_key, model_name] = val_mistakes
            train_error = f"{train_mistakes}/{len(y_train)} ({train_rate:.2%})"
            val_error = f"{val_mistakes}/{len(y_val)} ({val_rate:.2%})"

            print(f"{feature_name:<12} {model_name:<22} {train_error:<20} {val_error}")
    
    reconstruction(args.output, val, x_val, x_val_pca, pca, models)
    personal(args.output, args.code, pca, models)

    # 先用验证错误数选方案，再读取测试集；保留训练集上拟合的对象
    selected = min(val_errors, key=lambda candidate: val_errors[candidate])
    
    test = read_data("test.npz")
    test_data = pixels(test["images"])
    if selected[0] == "pca":
        test_data = pca.transform(test_data)
    
    predictions = predict_labels(models[selected], test_data)
    # 输出预测结果
    csv_path = args.output / "test_predictions.csv"
    write_test_predictions(csv_path, test["ids"], predictions)
    print(f"Selected: {selected[0]} + {selected[1]}; test predictions: {csv_path}")


if __name__ == "__main__":
    main()
