import pandas as pd  # load and manipulate data
from sklearn.model_selection import train_test_split  # Dividing data into training and testing
from sklearn.preprocessing import LabelEncoder, StandardScaler  #LabelEncoder converts categorical data to numbers, StandardScaler normalizes feature values(converting all input columns into a similar scale ex Age: 25, 30, 40 -->> Age: 0.2, 0.5, 1.1)
from sklearn.neural_network import MLPClassifier # MLP(Multi-layer Perceptron classifier) for building the neural network model
from sklearn.metrics import accuracy_score  #Used to measure how accurate the model predictions are

# 1. Load dataset
df = pd.read_csv("train.csv")

# 2. Drop ID column
df.drop("Loan_ID", axis=1, inplace=True) # remove unnecessary column that doesn't contribute to prediction axiss=1 means remove column, inplace=True means modify the original dataframe instead of creating a new one.

# 3. Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True) #Replace all missing (NaN) values in numeric columns with their column average (mean).

# 4. Encode categorical columns
le = LabelEncoder()
for col in df.columns:  # iterate over the columns of the dataframe
    if df[col].dtype == 'object':  #Check if column is categorical (text type)
        df[col] = le.fit_transform(df[col]) # Converts text values into numbers
#This code is used to convert categorical (text) data into numeric form so that machine learning models can understand it.


# 5. Split features and target
X = df.drop("Loan_Status", axis=1) # Remove "Loan_Status" column and store remaining columns in X
y = df["Loan_Status"]  # Store only Loan_Status column in y
# This code is used to separate input features (X) and target output (y) in machine learning. 


# 6. Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)
# This code is used to scale (standardize) input features so all values are on the same range before training a machine learning model.


# 7. split the dataset into training data and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42    
)
# 🔹 1. X_train

# 👉 Input data used to train the model

# 🔹 2. X_test

# 👉 Input data used to test the model

# 🔹 3. y_train

# 👉 Correct answers for training data

# 🔹 4. y_test

# 👉 Correct answers for testing data

# 8. MLP with ReLU activation
model = MLPClassifier(
    hidden_layer_sizes=(10, 5),   # Two hidden layers with 10 and 5 neurons respectively
    activation='relu',   # 🔥 ReLU activation
    max_iter=500,  # Maximum number of training iterations (epochs) , Model will try learning up to 500 times, More iterations = better learning
    random_state=42 # Fixes randomness so results are same every time
)
# creates a Neural Network model (MLPClassifier) for classification problems like loan prediction.

# 9. Train model
model.fit(X_train, y_train)

# 10. Predictions
y_pred = model.predict(X_test)  #The trained model is used to predict output values for the test data.

# 11. Accuracy 
print("Accuracy:", accuracy_score(y_test, y_pred)) #It compares actual values (y_test) with predicted values (y_pred) and prints how many predictions are correct.

# 12. First 3 predictions
print("Predictions:", model.predict(X_test[:3])) 