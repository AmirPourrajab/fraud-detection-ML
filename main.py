import os
import joblib

os.makedirs("models",exist_ok=True)
os.makedirs("outputs",exist_ok=True)

data = {
    "transaction_amount": [20, 35, 50, 500, 700, 15, 40, 900, 1200, 25, 60, 800, 1000, 30, 45, 650, 1100, 55, 75, 950],
    "account_age_days": [400, 350, 500, 20, 15, 600, 450, 10, 5, 700, 300, 25, 8, 800, 550, 18, 6, 420, 390, 12],
    "transactions_today": [1, 2, 1, 8, 10, 1, 2, 12, 15, 1, 3, 9, 14, 1, 2, 11, 16, 2, 3, 13],
    "failed_login_attempts": [0, 0, 1, 4, 5, 0, 1, 6, 7, 0, 1, 5, 6, 0, 0, 4, 8, 1, 1, 7],
    "distance_from_home_km": [2, 5, 3, 120, 200, 1, 4, 300, 450, 2, 6, 180, 350, 3, 5, 160, 500, 4, 7, 280],
    "is_foreign_transaction": [0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1],
    "fraud": [0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]
}

import pandas as pd

df = pd.DataFrame(data)

x = df[[
    "transaction_amount"
    ,"account_age_days"
    ,"transactions_today"
    ,"failed_login_attempts"
    ,"distance_from_home_km"
    ,"is_foreign_transaction"
]]
y = df["fraud"]

from sklearn.model_selection import train_test_split

x_train , x_test , y_train , y_test = train_test_split(
    x,
    y,
    random_state=42,
    test_size=0.3
)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression())
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=42
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(probability=True, kernel="rbf"))
    ])
}

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay


for model_name , model in models.items():
    print("=" * 50)
    print(model_name)
    print("=" * 50)

    model.fit(x_train,y_train)

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)
    print(y_pred,y_proba)
    

    print(f"accuracy : {accuracy_score(y_test,y_pred)}")

    print(f"\nconfusconfusion_matrix : \n{confusion_matrix(y_test,y_pred)}")

    print(f"\nclassification report : {classification_report(y_test,y_pred)}")

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred
    )

    plt.title(f"{model_name} Confustion Matrix")
    plt.savefig(f"outputs/{model_name.replace(' ','_').lower()}_Confusion_Matrix.png")
    plt.close()


    svm_pipeline = Pipeline([
    ("scaler",StandardScaler()),
    ("model",SVC(probability=True))
])

param_grid = {
    "model__kernel":["linear","rbf"],
    "model__C" : [0.1,1,10],
    "model__gamma" :["scale",0.1,1]
}

grid = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

grid.fit(x,y)

print("="*50)
print("best SVM model")
print("="*50)

print(f"best parameters: {grid.best_params_}")
print(f"best score: {grid.best_score_}")


joblib.dump(best_model,"models/best_svm_model.pk1")
print("Best model saved to models/best_svm_model.pk1")



new_transaction = pd.DataFrame({
    "transaction_amount": [850],
    "account_age_days": [12],
    "transactions_today": [10],
    "failed_login_attempts": [5],
    "distance_from_home_km": [250],
    "is_foreign_transaction": [1]
})

best_model = grid.best_estimator_

prediction = best_model.predict(new_transaction)
probability = best_model.predict_proba(new_transaction)

print("=" * 50)
print("New Transaction Prediction")
print("=" * 50)

print("Prediction:")
print(prediction)

print("\nProbability:")
print(probability)

if prediction[0] == 1:
    print("\nResult: Fraud transaction")
else:
    print("\nResult: Normal transaction")

