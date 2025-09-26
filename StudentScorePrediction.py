import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error

# Set a style for the plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif']


def run_student_score_predictor():
    print("-------------------------------------------------------")
    print("             Student Score Prediction Project          ")
    print("-------------------------------------------------------")

    # Step 1: Data Generation
    np.random.seed(42)
    num_students = 100
    study_hours = np.random.uniform(2, 12, num_students)
    sleep_hours = np.random.uniform(4, 10, num_students)
    class_participation = np.random.randint(1, 10, num_students)
    exam_score = 40 + (study_hours * 5) + (sleep_hours * 2) + np.random.normal(0, 8, num_students)

    data = pd.DataFrame({
        'study_hours': study_hours,
        'sleep_hours': sleep_hours,
        'class_participation': class_participation,
        'exam_score': exam_score
    })
    data.loc[data.sample(frac=0.05).index, 'exam_score'] = np.nan

    # Step 2: Data Cleaning
    cleaned_data = data.dropna()

    # Show dataset + sample in subplot
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    sns.scatterplot(x='study_hours', y='exam_score', data=cleaned_data, color='#007bff', ax=ax[0])
    ax[0].set_title("Exam Scores vs Study Hours")
    ax[0].set_xlabel("Study Hours")
    ax[0].set_ylabel("Exam Score")

    # Show first rows of data as a table
    ax[1].axis('off')
    table_data = cleaned_data.head(10).round(2)
    table = ax[1].table(cellText=table_data.values,
                        colLabels=table_data.columns,
                        loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)
    ax[1].set_title("Sample of Student Dataset")
    plt.show()

    # Step 3: Linear Regression
    X = cleaned_data[['study_hours']]
    y = cleaned_data['exam_score']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    y_pred_linear = linear_model.predict(X_test)

    r2_linear = r2_score(y_test, y_pred_linear)
    mse_linear = mean_squared_error(y_test, y_pred_linear)

    # Show linear regression fit
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=X_test['study_hours'], y=y_test, color='#28a745', label='Actual Scores')
    sns.lineplot(x=X_test['study_hours'], y=y_pred_linear, color='#dc3545',
                 label='Predicted Scores', linewidth=2, linestyle='--')
    plt.title('Linear Regression: Predictions vs Actual')
    plt.xlabel('Study Hours')
    plt.ylabel('Exam Score')
    plt.text(8, 60, f"R² = {r2_linear:.3f}\nMSE = {mse_linear:.2f}",
             fontsize=12, bbox=dict(facecolor="white", alpha=0.8))
    plt.legend()
    plt.show()

    # Step 4: Polynomial Regression
    poly_features = PolynomialFeatures(degree=2)
    X_poly = poly_features.fit_transform(X)
    X_poly_train, X_poly_test, y_poly_train, y_poly_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

    poly_model = LinearRegression()
    poly_model.fit(X_poly_train, y_poly_train)
    y_pred_poly = poly_model.predict(X_poly_test)

    r2_poly = r2_score(y_poly_test, y_pred_poly)
    mse_poly = mean_squared_error(y_poly_test, y_pred_poly)

    sorted_zip = sorted(zip(X_test.values.flatten(), y_pred_poly))
    X_test_sorted, y_pred_poly_sorted = zip(*sorted_zip)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=X_test['study_hours'], y=y_test, color='#28a745', label='Actual Scores')
    sns.lineplot(x=X_test_sorted, y=y_pred_poly_sorted, color='#6f42c1',
                 label='Polynomial Predictions', linewidth=2)
    plt.title('Polynomial Regression (Degree 2)')
    plt.xlabel('Study Hours')
    plt.ylabel('Exam Score')
    plt.text(8, 60, f"R² = {r2_poly:.3f}\nMSE = {mse_poly:.2f}",
             fontsize=12, bbox=dict(facecolor="white", alpha=0.8))
    plt.legend()
    plt.show()

    # Step 5: Multi-Feature Linear Regression
    X_multi = cleaned_data[['study_hours', 'sleep_hours', 'class_participation']]
    y_multi = cleaned_data['exam_score']
    X_multi_train, X_multi_test, y_multi_train, y_multi_test = train_test_split(
        X_multi, y_multi, test_size=0.2, random_state=42)

    multi_model = LinearRegression()
    multi_model.fit(X_multi_train, y_multi_train)
    y_pred_multi = multi_model.predict(X_multi_test)

    r2_multi = r2_score(y_multi_test, y_pred_multi)
    mse_multi = mean_squared_error(y_multi_test, y_pred_multi)

    # Step 6: Comparison of Models (table + bar chart side by side)
    results = pd.DataFrame({
        'Model': ['Linear Regression', 'Polynomial Regression', 'Multi-Feature Linear Regression'],
        'R-squared': [r2_linear, r2_poly, r2_multi],
        'MSE': [mse_linear, mse_poly, mse_multi]
    }).sort_values(by='R-squared', ascending=False)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    # ✅ Fixed: no FutureWarning anymore
    sns.barplot(x='Model', y='R-squared', data=results,
                palette='viridis', hue='Model', legend=False, ax=ax[0])
    ax[0].set_title("R² Comparison of Models")
    ax[0].set_ylim(0, 1)

    ax[1].axis('off')
    table = ax[1].table(cellText=results.round(3).values,
                        colLabels=results.columns,
                        loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)
    ax[1].set_title("Model Performance Table")
    plt.show()


# Run
run_student_score_predictor()
