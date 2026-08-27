# 🏠 House Price Prediction System

A machine learning-based house price prediction system that estimates property prices based on features such as area, bedrooms, bathrooms, floors, parking, property age, and location.

The project includes data cleaning, exploratory data analysis, visualization, machine learning model training, evaluation, and an interactive Streamlit web application.

---

## 📌 Project Overview

The goal of this project is to build a machine learning model that can predict house prices using property data.

The project follows a complete machine learning workflow:

1. Data Loading
2. Data Inspection
3. Data Cleaning
4. Exploratory Data Analysis
5. Data Visualization
6. Feature Encoding
7. Train-Test Split
8. Model Training
9. Model Prediction
10. Model Evaluation
11. Interactive Streamlit Application

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

---

## 📊 Dataset

The dataset contains information about different properties and their prices.

| Feature | Description |
|---|---|
| Area | Property area in square feet |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Floors | Number of floors |
| Parking | Number of parking spaces |
| Property_Age | Age of the property |
| Location | Rural, Suburban, or Urban |
| Price | House price (Target Variable) |

---

## 🧹 Data Cleaning

The following preprocessing steps were performed:

- Checked for missing values
- Checked for duplicate records
- Removed duplicate rows
- Filled missing numerical values using the median
- Filled missing categorical values using the mode
- Handled invalid area values
- Handled negative property age values
- Encoded the categorical `Location` feature using one-hot encoding

---

## 🔍 Exploratory Data Analysis

### 1. Price Distribution

A histogram was used to understand the distribution of house prices.

![Price Distribution](screenshots/price_distribution.png)

---

### 2. Area vs House Price

A scatter plot was used to analyze the relationship between property area and house price.

![Area vs Price](screenshots/area_vs_price.png)

The analysis showed a strong positive relationship between area and house price.

---

### 3. Average House Price by Location

The average house price was calculated for each location category.

![Average Price by Location](screenshots/location_prices.png)

The analysis showed the following pattern:

**Rural < Suburban < Urban**

This indicates that location is an important factor affecting house prices in the dataset.

---

## 🤖 Machine Learning Model

### Linear Regression

A **Linear Regression** model was used to predict house prices.

The dataset was divided into:

- **80% Training Data**
- **20% Testing Data**

The model was trained using the following features:

- Area
- Bedrooms
- Bathrooms
- Floors
- Parking
- Property Age
- Location

---

## 📈 Model Evaluation

The model was evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

The model achieved an **R² score of approximately 0.86**.

### Actual vs Predicted Prices

The actual and predicted house prices were compared using a scatter plot.

![Actual vs Predicted](screenshots/actual_vs_predicted.png)

---

## 🌐 Streamlit Web Application

The trained machine learning model was integrated into an interactive Streamlit web application.

Users can enter:

- Area
- Number of bedrooms
- Number of bathrooms
- Number of floors
- Parking spaces
- Property age
- Location

The application then generates an estimated house price.

### Application Preview

![Streamlit Application](screenshots/streamlit_app.png)

---

## ▶️ How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project directory
cd House-Price-Prediction

3. Create a virtual environment
python -m venv venv

4. Activate the virtual environment
Windows
venv\Scripts\activate

5. Install dependencies
pip install -r requirements.txt

6. Run the Streamlit application
streamlit run app.py

The application will open in your browser.

📂 Project Structure
House-Price-Prediction/
│
├── dataset/
│   └── house_prices.csv
│
├── screenshots/
│   ├── price_distribution.png
│   ├── area_vs_price.png
│   ├── location_prices.png
│   ├── actual_vs_predicted.png
│   └── streamlit_app.png
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
💡 Key Findings
Property area has a strong positive relationship with house price.
Urban properties have a higher average price than suburban and rural properties in this dataset.
Location is an important feature for price prediction.
The Linear Regression model achieved an R² score of approximately 0.86.
The trained model can be used through an interactive Streamlit interface.
🚀 Future Improvements
Test additional regression algorithms such as Random Forest and Gradient Boosting
Perform hyperparameter tuning
Apply feature engineering
Use cross-validation
Add more real-world property features
Compare multiple machine learning models
Deploy the Streamlit application online

👩‍💻 Author
Haneya Kulsum P
BSc Artificial Intelligence | 2026 Graduate