import pandas as pd
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv("../data/raw/Churn_Modelling.csv")

# Remove unnecessary columns
df = df.drop(
    columns=[
        "RowNumber",
        "CustomerId",
        "Surname"
    ]
)

# Features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Encode categorical variables
X = pd.get_dummies(
    X,
    columns=["Geography", "Gender"],
    drop_first=True
)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)