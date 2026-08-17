# Customer Purchase Prediction 🌳

A beginner-friendly Machine Learning project that predicts whether a customer will purchase a product based on **Country, Age, and Salary**.

The project demonstrates a complete basic classification workflow using **Pandas** and **Scikit-learn**, with a Decision Tree Classifier.

## 📌 Project Overview

### Problem

Given customer information such as:

- Country
- Age
- Salary

predict whether the customer will purchase a product:

- `No` → `0`
- `Yes` → `1`

This is a **binary classification** problem because the target has two possible classes.

## 🗂️ Dataset

The dataset contains the following columns:

| Column | Description | Type |
|---|---|---|
| Country | Customer's country | Categorical |
| Age | Customer's age | Numerical |
| Salary | Customer's salary | Numerical |
| Purchased | Whether the customer purchased | Target |

Example:

```text
Country   Age   Salary   Purchased
France    44    72000    No
Spain     27    48000    Yes
Germany   30    54000    No
```

## 🔄 Machine Learning Workflow

```text
Raw Dataset
    ↓
Load with Pandas
    ↓
Check missing values
    ↓
Fill missing numerical values
    ↓
Encode categorical data
    ↓
Separate X and y
    ↓
Train/Test Split
    ↓
Train Decision Tree
    ↓
Predict on test data
    ↓
Evaluate accuracy
```

## 🧹 Data Preprocessing

### Missing Values

Missing values in numerical columns are filled using the column mean.

```python
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Salary"] = df["Salary"].fillna(df["Salary"].mean())
```

### Categorical Encoding

`Country` is converted from text into numerical labels using `LabelEncoder`.

```python
from sklearn.preprocessing import LabelEncoder

label = LabelEncoder()
df["Country"] = label.fit_transform(df["Country"])
```

The target column is converted from `Yes/No` to `1/0`.

```python
df["Purchased"] = df["Purchased"].map({
    "No": 0,
    "Yes": 1
})
```

## 🌳 Model: Decision Tree Classifier

The project uses:

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)
```

### Why Decision Tree?

A Decision Tree learns a sequence of conditions such as:

```text
Is Age <= threshold?
        ↓
     Yes / No
        ↓
Is Salary <= threshold?
        ↓
     Yes / No
        ↓
Prediction: Purchased / Not Purchased
```

Decision Trees are also useful for learning because their decisions are relatively easy to interpret.

### Gini Criterion

`criterion="gini"` tells the tree how to measure the impurity of a split.

The tree searches for splits that make the resulting groups as pure as possible.

### Max Depth

`max_depth=3` limits the maximum depth of the tree.

This helps control model complexity and can reduce overfitting, especially with small datasets.

## 📏 Feature Scaling

Feature scaling is **not required for a Decision Tree**.

For example:

```text
Age     → 44
Salary  → 72000
```

The tree compares values against thresholds, rather than calculating distance or relying on feature magnitude.

Therefore, this project does not need StandardScaler or MinMaxScaler for the Decision Tree.

## 🧪 Train/Test Split

The dataset is divided into training and testing sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

The training data is used to learn the model, while the test data is used to evaluate performance on unseen examples.

## 📊 Prediction and Evaluation

Prediction:

```python
y_pred = model.predict(X_test)
```

Accuracy:

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print(accuracy)
```

Accuracy is:

```text
Correct predictions / Total predictions
```

Because this is a very small practice dataset, the measured accuracy can change significantly depending on the train/test split.

## 📁 Project Structure

```text
customer-purchase-prediction/
│
├── data/
│   ├── Data.csv
│   └── practice-dataset...
│
├── notebook/
│   └── DecisionTree.ipynb
│
└── README.md
```

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- VS Code
- Git & GitHub

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd customer-purchase-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install pandas numpy scikit-learn jupyter
```

### 5. Open the notebook

Open:

```text
notebook/DecisionTree.ipynb
```

Run the cells from top to bottom.

## 🎯 Learning Goals

This project was created to practice:

- Data loading with Pandas
- Missing-value handling
- Categorical encoding
- Feature/target separation
- Train/test splitting
- Decision Tree classification
- Gini impurity
- Decision Tree depth
- Model prediction
- Accuracy evaluation
- Basic Git/GitHub workflow

## ⚠️ Note

This is a **small educational dataset**. Its accuracy should not be treated as evidence that the model will perform well on real-world customer data.

For a production ML system, additional data, proper validation, feature engineering, model comparison, and more appropriate evaluation metrics would be required.

---

## 👨‍💻 Project

**Customer Purchase Prediction**

Built as part of an ongoing Machine Learning learning journey.
