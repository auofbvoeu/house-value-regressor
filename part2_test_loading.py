from part2_house_value_regression import load_regressor
import pandas as pd

def main():
    # Load regressor from pickle
    reg = load_regressor()

    # Load data
    data = pd.read_csv("housing.csv")
    x = data.loc[:, data.columns != "median_house_value"]
    y = data.loc[:, ["median_house_value"]]

    print("Score:", reg.score(x, y))

if __name__ == "__main__":
    main()
