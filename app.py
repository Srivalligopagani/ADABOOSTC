import streamlit as st
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = AdaBoostClassifier(
    n_estimators=100,
    learning_rate=1.0,
    random_state=42
)

model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))

# Streamlit UI
st.title("AdaBoost Classifier")
st.write(f"Model Accuracy: {accuracy:.4f}")

st.header("Enter Feature Values")

features = []

for i in range(X.shape[1]):
    value = st.number_input(
        f"Feature {i+1}",
        value=0.0,
        format="%.4f"
    )
    features.append(value)

if st.button("Predict"):

    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)[0]

    if prediction == 1:
        st.success("Prediction: Benign")
    else:
        st.error("Prediction: Malignant")