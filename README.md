# ***Customer Churn Prediction using ANN & Streamlit***

*This project implements an end-to-end Customer Churn Prediction system using an Artificial Neural Network (ANN). The model predicts whether a customer is likely to leave a service based on demographic and behavioral data. The trained model achieves **~86.2% accuracy** and is deployed using a **Streamlit web application** for real-time predictions.*

---

### ⭐ Features

* Load and preprocess customer churn dataset
* Encode categorical variables (Gender, Geography)
* Scale numerical features using StandardScaler
* Build and train an ANN model
* Evaluate model using accuracy and loss
* Save trained model and preprocessing objects
* Deploy prediction system using Streamlit

---

### 🧠 Model Architecture

* Input Layer: Customer feature vector
* Dense Layer: 128 neurons, ReLU
* Dense Layer: 64 neurons, ReLU
* Output Layer: 1 neuron, Sigmoid
* Loss Function: Binary Cross-Entropy

---

### 📥 Dataset Loading

<pre>
import pandas as pd

data = pd.read_csv("Churn_Modelling.csv")
</pre>

---

### 🧹 Data Preprocessing

<pre>
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# Encode Gender
label_encoder_gender = LabelEncoder()
data['Gender'] = label_encoder_gender.fit_transform(data['Gender'])

# One-Hot Encode Geography
onehot_encoder_geo = OneHotEncoder()
geo_encoded = onehot_encoder_geo.fit_transform(
    data[['Geography']]
).toarray()

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
</pre>

---

### 🏗️ Model Building

<pre>
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(128, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(64, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
</pre>

---

### ⚙️ Compile the Model

<pre>
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
</pre>

---

### 🏋️ Training

<pre>
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2
)
</pre>

---

### 📊 Evaluation

<pre>
loss, accuracy = model.evaluate(X_test, y_test)
print("Accuracy:", accuracy)
print("Loss:", loss)
</pre>

**Model Accuracy:** **86.2%**
**Model Loss:** **0.335**

---

### 🔍 Prediction Example

<pre>
prediction = model.predict(X_test[0].reshape(1, -1))

if prediction > 0.5:
    print("Customer is likely to churn")
else:
    print("Customer is not likely to churn")
</pre>

---

### 🖥️ Streamlit Web Application

The project includes an interactive Streamlit app that allows users to:

* Enter customer details
* Click a **Predict** button
* View churn probability and prediction result instantly

#### 🔹 Streamlit App Interface

<img src=".\streamlit_interfacepng.png" width="700"/>

#### 🔹 Churn Prediction Result

<img src=".\streamlit_pred_Interface.png" width="700"/>

---

### 📁 Project Structure

<pre>
Customer-Churn-Prediction/
│
├── app.py                         # Streamlit application
├── experiment.ipynb               # Model training & evaluation
├── prediction.ipynb               # Prediction testing
├── Churn_Modelling.csv            # Dataset
│
├── model.h5                       # Trained ANN model
├── scaler.pkl                     # StandardScaler
├── label_encoder_gender.pkl       # Label Encoder (Gender)
├── onehot_encoder_geo.pkl         # One-Hot Encoder (Geography)
│
├── requirements.txt               # Project dependencies
├── streamlit_interfac.png         # Streamlit UI screenshot
├── streamlit_pred_Interface.png   # Prediction result screenshot
└── README.md                      # Project documentation
</pre>

---

### ⚙️ Installation & Setup

#### 1️⃣ Clone the Repository

<pre>
git clone https://github.com/manteshswami/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
</pre>

#### 2️⃣ Create Virtual Environment (Optional)

<pre>
python -m venv venv
</pre>

Activate the environment:

<pre>
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux / Mac
</pre>

#### 3️⃣ Install Dependencies

<pre>
pip install -r requirements.txt
</pre>

#### 4️⃣ Run the Streamlit App

<pre>
streamlit run app.py
</pre>

---

### 📥 Input Features

* Credit Score
* Geography
* Gender
* Age
* Tenure
* Balance
* Number of Products
* Credit Card Availability
* Active Member Status
* Estimated Salary

---

### 📤 Prediction Output

* **Churn Probability (0–1)**
* **Classification Result:**

  * ✅ Not Likely to Churn
  * 🚨 Likely to Churn

---

### 🚀 Future Improvements

* Improve model using advanced architectures
* Add ROC-AUC and confusion matrix
* Deploy on Streamlit Cloud / Render
* Add explainability using SHAP or LIME

---

### 👤 Author

#### **Mantesh Swami**

BE – Artificial Intelligence & Data Science

---
