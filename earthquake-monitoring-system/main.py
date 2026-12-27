from eda import run_eda
from extract import extract
from load import load
from ml import run_ml
from torch_ml import run_torch_ml
from transform import transform

def main():
    print("== Step 1: extract ==")
    extract()

    print("\n== Step 2: transform ==")
    clean_df = transform()

    print("\n== Step 3: load ==")
    load(clean_df)

    print("\n== Step 4: EDA ==")
    run_eda()

    print("\n== Step 5: machine learning ==")
    run_ml()

    print("\n== Step 6: deep learning (PyTorch + MLflow) ==")
    run_torch_ml()

    print("\nDone. Open web/index.html through a local server to see the dashboard,")
    print("and 'mlflow ui --port 5000' to browse every experiment.")


if __name__ == "__main__":
    main()
