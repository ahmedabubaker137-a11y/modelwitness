from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)]).assign(target=y)
path = Path(__file__).with_name("demo.csv")
frame.to_csv(path, index=False)
print(path)
