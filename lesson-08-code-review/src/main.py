from src.data import load_data, split_data
from src.cleaning import clean_data
from src.features import add_time_features
from src.model import TaxiFareModel

DATA_PATH = "data/main.csv"


def main():
    raw_data = load_data(DATA_PATH)
    clean = clean_data(raw_data)
    processed_data = add_time_features(clean)
    X_train, X_test, y_train, y_test = split_data(processed_data)

    model = TaxiFareModel()
    model.tune(X_train, y_train)
    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)
    print(f"R²: {score:.2f}")
    model.log_experiment(score, data_path=DATA_PATH, n_rows=len(processed_data))


if __name__ == "__main__":
    main()
