import csv
import math
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "enzyme_substrate_toy.csv"

FAMILIES = [
    "itaconate_defense",
    "steroid_binding",
    "aromatic_metabolism",
    "general_dehydrogenase",
]

FEATURE_NAMES = [
    "bias",
    "protein_length_scaled",
    "charged_fraction",
    "hydrophobic_fraction",
    "substrate_acidic",
    "substrate_aromatic",
    "substrate_steroid_like",
    "substrate_itaconate_like",
    "family_itaconate_defense",
    "family_steroid_binding",
    "family_aromatic_metabolism",
    "family_general_dehydrogenase",
    "itaconate_family_x_itaconate_substrate",
    "steroid_family_x_steroid_substrate",
    "aromatic_family_x_aromatic_substrate",
    "dehydrogenase_family_x_acidic_substrate",
]


def load_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def row_to_features(row):
    is_itaconate_family = 1.0 if row["family"] == "itaconate_defense" else 0.0
    is_steroid_family = 1.0 if row["family"] == "steroid_binding" else 0.0
    is_aromatic_family = 1.0 if row["family"] == "aromatic_metabolism" else 0.0
    is_dehydrogenase_family = 1.0 if row["family"] == "general_dehydrogenase" else 0.0
    substrate_acidic = float(row["acidic"])
    substrate_aromatic = float(row["aromatic"])
    substrate_steroid = float(row["steroid_like"])
    substrate_itaconate = float(row["itaconate_like"])

    features = [
        1.0,
        float(row["protein_length"]) / 500.0,
        float(row["charged_fraction"]),
        float(row["hydrophobic_fraction"]),
        substrate_acidic,
        substrate_aromatic,
        substrate_steroid,
        substrate_itaconate,
    ]
    features.extend(1.0 if row["family"] == family else 0.0 for family in FAMILIES)
    features.extend(
        [
            is_itaconate_family * substrate_itaconate,
            is_steroid_family * substrate_steroid,
            is_aromatic_family * substrate_aromatic,
            is_dehydrogenase_family * substrate_acidic,
        ]
    )
    return features


def sigmoid(value):
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def predict_probability(weights, features):
    score = sum(weight * feature for weight, feature in zip(weights, features))
    return sigmoid(score)


def train_logistic_regression(rows, learning_rate=0.35, epochs=2500):
    weights = [0.0 for _ in FEATURE_NAMES]
    examples = [(row_to_features(row), int(row["label"])) for row in rows]

    for _ in range(epochs):
        gradients = [0.0 for _ in weights]
        for features, label in examples:
            prediction = predict_probability(weights, features)
            error = prediction - label
            for index, feature in enumerate(features):
                gradients[index] += error * feature

        for index in range(len(weights)):
            weights[index] -= learning_rate * gradients[index] / len(examples)

    return weights


def accuracy(weights, rows):
    correct = 0
    for row in rows:
        probability = predict_probability(weights, row_to_features(row))
        predicted = 1 if probability >= 0.5 else 0
        correct += predicted == int(row["label"])
    return correct / len(rows)


def train_test_split(rows):
    train_rows = []
    test_rows = []
    for index, row in enumerate(rows):
        if index % 5 == 0:
            test_rows.append(row)
        else:
            train_rows.append(row)
    return train_rows, test_rows


def print_feature_weights(weights):
    print("\nLearned feature weights")
    print("-----------------------")
    ordered = sorted(zip(FEATURE_NAMES, weights), key=lambda item: abs(item[1]), reverse=True)
    for name, weight in ordered:
        print(f"{name:32s} {weight: .3f}")


def demo_prediction(weights):
    new_pair = {
        "family": "itaconate_defense",
        "protein_length": "305",
        "charged_fraction": "0.24",
        "hydrophobic_fraction": "0.38",
        "acidic": "1",
        "aromatic": "0",
        "steroid_like": "0",
        "itaconate_like": "1",
    }
    probability = predict_probability(weights, row_to_features(new_pair))

    print("\nDemo prediction")
    print("---------------")
    print("Enzyme family: itaconate_defense")
    print("Substrate: itaconate-like acidic metabolite")
    print(f"Predicted match probability: {probability:.2%}")


def main():
    rows = load_rows(DATA_PATH)
    train_rows, test_rows = train_test_split(rows)
    weights = train_logistic_regression(train_rows)

    print("Mini enzyme-substrate ML model")
    print("==============================")
    print(f"Training examples: {len(train_rows)}")
    print(f"Test examples: {len(test_rows)}")
    print(f"Training accuracy: {accuracy(weights, train_rows):.2%}")
    print(f"Test accuracy: {accuracy(weights, test_rows):.2%}")
    print_feature_weights(weights)
    demo_prediction(weights)


if __name__ == "__main__":
    main()
