import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv("dataset/house_prices.csv")

# Display the first 5 rows
print(data.head())

# Dataset shape
print("\nDataset Shape:")
print(data.shape)

# Column names
print("\nColumn Names:")
print(data.columns)

# Dataset information
print("\nDataset Information:")
print(data.info())

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(data.duplicated().sum())

# Remove duplicate rows
data = data.drop_duplicates()

print("\nShape after removing duplicates:")
print(data.shape)

# Handle missing values
data["Area"] = data["Area"].fillna(data["Area"].median())
data["Bathrooms"] = data["Bathrooms"].fillna(data["Bathrooms"].median())
data["Parking"] = data["Parking"].fillna(data["Parking"].median())
data["Location"] = data["Location"].fillna(data["Location"].mode()[0])

# Handle invalid values
data.loc[data["Area"] <= 0, "Area"] = data["Area"].median()
data.loc[data["Property_Age"] < 0, "Property_Age"] = data["Property_Age"].median()

# Check the dataset after cleaning
print("\nAfter Cleaning - Missing Values:")
print(data.isnull().sum())

print("\nMinimum Values After Cleaning:")
print(data[["Area", "Property_Age"]].min())

print("\nFinal Dataset Shape:")
print(data.shape)

# Price statistics
print("\nPrice Statistics:")
print("Average Price:", data["Price"].mean())
print("Minimum Price:", data["Price"].min())
print("Maximum Price:", data["Price"].max())


# --------------------------------------------------
# VISUALIZATION 1: Price Distribution
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.hist(data["Price"], bins=20)
plt.xlabel("House Price")
plt.ylabel("Number of Houses")
plt.title("Distribution of House Prices")
plt.show()


# --------------------------------------------------
# VISUALIZATION 2: Area vs Price
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.scatter(data["Area"], data["Price"])
plt.xlabel("Area")
plt.ylabel("House Price")
plt.title("Area vs House Price")
plt.show()


# --------------------------------------------------
# CORRELATION: Area and Price
# --------------------------------------------------

correlation = data["Area"].corr(data["Price"])

print("\nCorrelation between Area and Price:")
print(correlation)


# --------------------------------------------------
# AVERAGE PRICE BY LOCATION
# --------------------------------------------------

location_prices = data.groupby("Location")["Price"].mean()

print("\nAverage Price by Location:")
print(location_prices)


# --------------------------------------------------
# VISUALIZATION 3: Average Price by Location
# --------------------------------------------------

location_avg = data.groupby("Location")["Price"].mean()

location_avg.plot(kind="bar", figsize=(8, 5))

plt.title("Average House Price by Location")
plt.xlabel("Location")
plt.ylabel("Average Price")
plt.xticks(rotation=0)
plt.show()

# --------------------------------------------------
# MACHINE LEARNING: DATA PREPARATION
# --------------------------------------------------

# Convert Location into numerical values
data = pd.get_dummies(data, columns=["Location"], drop_first=True)

print("\nDataset after encoding Location:")
print(data.head())

print("\nNew Column Names:")
print(data.columns)

# --------------------------------------------------
# STEP 2: SEPARATE FEATURES AND TARGET
# --------------------------------------------------

# Features (input variables)
X = data.drop("Price", axis=1)

# Target (value we want to predict)
y = data["Price"]

print("\nFeatures (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

print("\nFeature Columns:")
print(X.columns)

# --------------------------------------------------
# STEP 3: TRAIN-TEST SPLIT
# --------------------------------------------------

from sklearn.model_selection import train_test_split

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Target Shape:")
print(y_train.shape)

print("\nTesting Target Shape:")
print(y_test.shape)

# --------------------------------------------------
# STEP 4: TRAIN LINEAR REGRESSION MODEL
# --------------------------------------------------

from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nLinear Regression Model trained successfully!")

# --------------------------------------------------
# STEP 5: MAKE PREDICTIONS
# --------------------------------------------------

# Predict house prices using the test data
y_pred = model.predict(X_test)

print("\nPredicted House Prices:")
print(y_pred[:10])

print("\nActual House Prices:")
print(y_test.head(10).values)

# --------------------------------------------------
# STEP 6: MODEL EVALUATION
# --------------------------------------------------

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)

# --------------------------------------------------
# STEP 7: ACTUAL VS PREDICTED PRICE
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

# Perfect prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")

plt.show()

# --------------------------------------------------
# STEP 8: HOUSE PRICE PREDICTION SYSTEM
# --------------------------------------------------

# Get house details from the user
area = float(input("Enter Area (sq ft): "))
bedrooms = int(input("Enter Number of Bedrooms: "))
bathrooms = float(input("Enter Number of Bathrooms: "))
floors = float(input("Enter Number of Floors: "))
parking = float(input("Enter Number of Parking Spaces: "))
property_age = float(input("Enter Property Age (years): "))

print("\nLocation Options:")
print("1. Rural")
print("2. Suburban")
print("3. Urban")

location_choice = int(input("Choose Location (1/2/3): "))

# Create location values
location_suburban = 0
location_urban = 0

if location_choice == 2:
    location_suburban = 1
elif location_choice == 3:
    location_urban = 1

# Create input data in the same format used during training
new_house = pd.DataFrame({
    "Area": [area],
    "Bedrooms": [bedrooms],
    "Bathrooms": [bathrooms],
    "Floors": [floors],
    "Parking": [parking],
    "Property_Age": [property_age],
    "Location_Suburban": [location_suburban],
    "Location_Urban": [location_urban]
})

# Make prediction
predicted_price = model.predict(new_house)

print("\n----------------------------------")
print("Predicted House Price:")
print("₹", round(predicted_price[0], 2))
print("----------------------------------")