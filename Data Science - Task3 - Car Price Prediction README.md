# Car Price Prediction

## Objective
Build a machine-learning regression model to estimate the selling price of a used car using details such as brand, age, kilometres driven, fuel type, seller type, transmission, and owner history.

## Steps Performed
1. Imported the required Python libraries for data handling, visualization, preprocessing, model training, and evaluation.
2. Loaded the **CarDekho used-car dataset** from `CAR DETAILS FROM CAR DEKHO.csv`.
3. Inspected the dataset structure, columns, data types, and missing values.
4. Checked for duplicate records and removed duplicates. The dataset was reduced from 4,340 rows to 3,577 rows.
5. Standardized categorical values by removing extra spaces and converting text to lowercase.
6. Created two new features:
   - `car_age`: calculated as 2026 minus the manufacturing year.
   - `brand`: extracted as the first word from the car name.
7. Selected the car details as input features (`X`) and `selling_price` as the target (`y`).
8. Performed exploratory data analysis using:
   - A histogram to view the selling-price distribution.
   - A box plot to compare prices by fuel type.
   - A scatter plot to study the relationship between car age and selling price.
   - A correlation heatmap for selling price, year, car age, and kilometres driven.
9. Split the data into training and testing sets using an 80:20 ratio.
10. Applied One-Hot Encoding to categorical features and Standard Scaling to numeric features using a `ColumnTransformer`.
11. Trained two regression models: Linear Regression and Random Forest Regressor (200 trees).
12. Evaluated both models using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² score.
13. Compared model performance with charts, plotted actual versus predicted prices for the model with the higher R² score, and visualized the top feature importances (or absolute coefficients).

## Tools Used
- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn (`train_test_split`, `OneHotEncoder`, `StandardScaler`, `ColumnTransformer`, `Pipeline`, `LinearRegression`, `RandomForestRegressor`, and regression metrics)
- Dataset: `CAR DETAILS FROM CAR DEKHO.csv`

## Outcome
The notebook prepares and cleans the used-car dataset, performs exploratory analysis, and trains two regression models to predict car selling prices. It includes model comparison using MAE, RMSE, and R², along with actual-versus-predicted and feature-importance visualizations. The saved notebook does not contain the displayed evaluation table values, so the winning model and its numerical performance are not stated here. Run the notebook with the dataset to obtain those results.

## Possible Improvements
- Apply a log transformation to the selling-price target if appropriate.
- Try Gradient Boosting and tune model hyperparameters using cross-validation.
- Extract additional information, such as engine and variant, from the car name.
