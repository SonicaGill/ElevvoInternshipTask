import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif']


def run_loan_approval_predictor():
    print("-------------------------------------------------------")
    print("           Loan Approval Prediction Project            ")
    print("-------------------------------------------------------")

    # Step 1: Data Generation
    print("\n[INFO] Generating synthetic loan approval dataset...")

    np.random.seed(42)
    num_applicants = 614

    gender = np.random.choice(['Male', 'Female'], size=num_applicants, p=[0.8, 0.2])
    married = np.random.choice(['Yes', 'No'], size=num_applicants, p=[0.65, 0.35])
    dependents = np.random.choice(['0', '1', '2', '3+'], size=num_applicants, p=[0.58, 0.17, 0.16, 0.09])
    education = np.random.choice(['Graduate', 'Not Graduate'], size=num_applicants, p=[0.78, 0.22])
    self_employed = np.random.choice(['Yes', 'No'], size=num_applicants, p=[0.14, 0.86])

    applicant_income = np.random.randint(1500, 100000, size=num_applicants)
    coapplicant_income = np.random.randint(0, 40000, size=num_applicants)
    loan_amount = np.random.randint(50, 700, size=num_applicants) * 1000
    loan_amount_term = np.random.choice([120, 180, 240, 360], size=num_applicants, p=[0.03, 0.03, 0.04, 0.9])
    credit_history = np.random.choice([0, 1], size=num_applicants, p=[0.15, 0.85])
    property_area = np.random.choice(['Urban', 'Semiurban', 'Rural'], size=num_applicants, p=[0.33, 0.33, 0.34])
    loan_status = np.random.choice(['Y', 'N'], size=num_applicants, p=[0.7, 0.3])

    data = pd.DataFrame({
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_amount_term,
        'Credit_History': credit_history,
        'Property_Area': property_area,
        'Loan_Status': loan_status
    })

    # Introduce some missing values
    data.loc[data.sample(frac=0.05).index, 'Loan_Status'] = np.nan
    data.loc[data.sample(frac=0.05).index, 'Gender'] = np.nan
    data.loc[data.sample(frac=0.05).index, 'LoanAmount'] = np.nan

    print("[INFO] Dataset created successfully.")
    print(data.head())

    # Step 2: Data Cleaning
    print("\n[INFO] Cleaning data...")

    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
        data[col].fillna(data[col].mode()[0], inplace=True)
    for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
        data[col].fillna(data[col].median(), inplace=True)
    data.dropna(subset=['Loan_Status'], inplace=True)

    # Step 3: Encoding
    print("\n[INFO] Encoding categorical features...")

    X = data.drop('Loan_Status', axis=1)
    y = data['Loan_Status']
    X = pd.get_dummies(X, drop_first=True)

    le = LabelEncoder()
    y = le.fit_transform(y)

    # Step 4: Visualize Class Imbalance + Table of First 5 Rows
    print("\n[INFO] Visualizing class imbalance + showing sample data...")

    fig, ax = plt.subplots(1, 2, figsize=(18, 6))

    sns.countplot(x='Loan_Status', data=data, palette='coolwarm', ax=ax[0])
    ax[0].set_title('Original Loan Status Distribution', fontsize=16)
    ax[0].set_xlabel('Loan Status', fontsize=12)
    ax[0].set_ylabel('Count', fontsize=12)

    # Table for first 5 rows
    ax[1].axis("off")
    table = ax[1].table(cellText=data.head().values,
                        colLabels=data.columns,
                        cellLoc='center',
                        loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.2)
    ax[1].set_title("Sample of Raw Data", fontsize=16)

    plt.show()

    # Step 5: SMOTE
    print("\n[BONUS] Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled,
                                                        test_size=0.2, random_state=42)

    # Step 6: Model Training + Evaluation
    print("\n[INFO] Training models...")

    # Logistic Regression
    lr_model = LogisticRegression(solver='liblinear', random_state=42)
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)

    # Decision Tree
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)

    # Comparison
    lr_f1 = f1_score(y_test, y_pred_lr)
    dt_f1 = f1_score(y_test, y_pred_dt)

    results = pd.DataFrame({
        'Model': ['Logistic Regression', 'Decision Tree'],
        'F1-Score': [lr_f1, dt_f1],
        'Accuracy': [lr_model.score(X_test, y_test), dt_model.score(X_test, y_test)]
    }).sort_values(by='F1-Score', ascending=False)

    print(results)

    # Step 7: Graph + Table of Results
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))

    sns.barplot(x='Model', y='F1-Score', data=results,
                palette='magma', hue='Model', legend=False, ax=ax[0])
    ax[0].set_title('F1-Score Comparison of Models', fontsize=16)
    ax[0].set_ylim(0, 1)

    # Table of results
    ax[1].axis("off")
    table = ax[1].table(cellText=results.round(3).values,
                        colLabels=results.columns,
                        cellLoc='center',
                        loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)
    ax[1].set_title("Model Performance Table", fontsize=16)

    plt.show()


# Run
run_loan_approval_predictor()
