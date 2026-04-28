import joblib
import mlflow
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

data = load_iris()
X, y = data.data, data.target

model = LogisticRegression(max_iter=200)

mlflow.start_run()

model.fit(X, y)

accuracy = model.score(X, y)

mlflow.log_metric("accuracy", accuracy)
mlflow.sklearn.log_model(model, "model")

joblib.dump(model, "model.pkl")

mlflow.end_run()

print("Model trained successfully")