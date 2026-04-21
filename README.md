# Importing the Necessary Library
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
# Loading the Datasets
df=pd.read_csv('Data_sets/Student_data.csv')
## Data explorations and the Initial Inspection
df.head()
## Informations about the data
df.info()
## Describing summary of the datasets
df.describe()
## Visulizations of shape of the data
df.shape
## Vision over a columns in a datasets
list(df.columns)
# Handling missing values
## Finding the Missing columns
df.isnull().sum()
## Listing the categorical and the Numerical columns
categorical_columns=df.select_dtypes(include=['category','object']).columns
numerical_columns=df.select_dtypes(exclude=['category','object']).columns                                    
## Filling the Missing values in a categorical columns with mode
### Before Missing Values in a categorial columns
df[categorical_columns].isnull().sum()
df[categorical_columns]=df[categorical_columns].fillna(df[categorical_columns].mode().iloc[0])
df[categorical_columns].isnull().sum()
## Filling a missing values of Numerical columns with mean or mode.
df[numerical_columns].isnull().sum()
plt.figure(figsize=(10, 6))
sns.boxplot(data=df[numerical_columns])
plt.xticks(rotation=45)
plt.title('Box plot of numerical columns')
plt.show()
df[numerical_columns]=df[numerical_columns].fillna(df[numerical_columns].mean())
df[numerical_columns].isnull().sum()
df[numerical_columns].head()
df[categorical_columns].head()
# To determine whether numerical columns follow a normal distribution, you can perform statistical tests or visual inspections. Normal distribution, also known as Gaussian distribution, is characterized by a bell-shaped curve where the data cluster around the mean, with most values close to the mean and fewer values farther away.
#### Visual Inspection: Create visualizations like histograms or QQ plots (Quantile-Quantile plots) to visually assess the distribution of your numerical data. A histogram can show the shape of the data distribution, while a QQ plot compares the quantiles of your data against those expected from a normal distribution. A linear pattern in a QQ plot suggests the data is normally distributed.
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import pandas as pd
import numpy as np


# Create a figure and axes for subplots
num_cols = len(numerical_columns)
fig, axes = plt.subplots(num_cols, 2, figsize=(16, num_cols * 4))

# Plotting histograms and Q-Q plots for each numerical column
for i, col in enumerate(numerical_columns):
    # Histogram on the left subplot
    sns.histplot(df[col], kde=True, ax=axes[i, 0], stat='density', linewidth=0.5)
    axes[i, 0].set_title(f'Histogram of {col}')
    axes[i, 0].set_xlabel('')
    axes[i, 0].set_ylabel('Density')
    axes[i, 0].grid(True, linestyle='--', alpha=0.7)
    
    # Q-Q plot on the right subplot
    stats.probplot(df[col], plot=axes[i, 1], dist='norm', fit=True)
    axes[i, 1].get_lines()[0].set_markersize(2.0)  # Adjust marker size for clarity
    axes[i, 1].grid(True, linestyle='--', alpha=0.7)
    axes[i, 1].set_title(f'Q-Q Plot for {col}')
    axes[i, 1].set_xlabel('Theoretical Quantiles')
    axes[i, 1].set_ylabel('Sample Quantiles')

# Adjust layout and display the plots
plt.tight_layout(pad=3.0)
plt.show()

#### Statistical Tests: Use statistical methods such as the Shapiro-Wilk test or Kolmogorov-Smirnov test. These tests evaluate whether a sample of data comes from a normal distribution. If the p-value from these tests is greater than a chosen significance level (e.g., 0.05), it suggests that the data may follow a normal distribution.

#### Descriptive Statistics: Calculate descriptive statistics such as mean, median, and standard deviation. For normally distributed data, the mean and median are typically close in value, and about 68% of the data falls within one standard deviation of the mean, 95% within two standard deviations, and 99.7% within three standard deviations.
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import anderson, jarque_bera, shapiro,normaltest,kstest
from statsmodels.stats.diagnostic import lilliefors  # Corrected import


# Function to perform normality tests
def test_normality(df, col):
    print(f'Column: {col}')
    
    # Shapiro-Wilk test
    stat_shapiro, p_shapiro = shapiro(df[col])
    print(f'Shapiro-Wilk Test: Statistics={stat_shapiro:.3f}, p-value={p_shapiro:.3f}')
    if p_shapiro > 0.05:
        print(f'Shapiro-Wilk Test: {col} looks normally distributed (fail to reject H0)')
    else:
        print(f'Shapiro-Wilk Test: {col} does not look normally distributed (reject H0)')
    
    # Anderson-Darling test
    result_anderson = anderson(df[col])
    print(f'Anderson-Darling Test: Statistics={result_anderson.statistic:.3f}')
    print(f'Anderson-Darling Test: Critical Values: {result_anderson.critical_values}')
    if result_anderson.statistic < result_anderson.critical_values[2]:
        print(f'Anderson-Darling Test: {col} looks normally distributed (fail to reject H0)')
    else:
        print(f'Anderson-Darling Test: {col} does not look normally distributed (reject H0)')
    
    # Jarque-Bera test
    jb_stat, p_val_jb = jarque_bera(df[col])
    print(f'Jarque-Bera Test: JB statistic={jb_stat:.3f}, p-value={p_val_jb:.3f}')
    if p_val_jb > 0.05:
        print(f'Jarque-Bera Test: {col} looks normally distributed (fail to reject H0)')
    else:
        print(f'Jarque-Bera Test: {col} does not look normally distributed (reject H0)')


# D'Agostino and Pearson's test
    stat_agostino, p_agostino = normaltest(df[col])
    print(f"D'Agostino and Pearson's Test: Statistics={stat_agostino:.3f}, p-value={p_agostino:.3f}")
    if p_agostino > 0.05:
        print(f"D'Agostino and Pearson's Test: {col} looks normally distributed (fail to reject H0)")
    else:
        print(f"D'Agostino and Pearson's Test: {col} does not look normally distributed (reject H0)")
    
    # Kolmogorov-Smirnov test
    ks_stat, p_ks = kstest(df[col], 'norm')
    print(f'Kolmogorov-Smirnov Test: KS statistic={ks_stat:.3f}, p-value={p_ks:.3f}')
    if p_ks > 0.05:
        print(f'Kolmogorov-Smirnov Test: {col} looks normally distributed (fail to reject H0)')
    else:
        print(f'Kolmogorov-Smirnov Test: {col} does not look normally distributed (reject H0)')
    
    # Lilliefors test
    stat_lilliefors, p_lilliefors = lilliefors(df[col])
    print(f'Lilliefors Test: Statistics={stat_lilliefors:.3f}, p-value={p_lilliefors:.3f}')
    if p_lilliefors > 0.05:
        print(f'Lilliefors Test: {col} looks normally distributed (fail to reject H0)')
    else:
        print(f'Lilliefors Test: {col} does not look normally distributed (reject H0)')
    
    print('\n')


# Perform normality tests for each numerical column
for col in numerical_columns:
    test_normality(df, col)

# The Shapiro-Wilk test rejects the null hypothesis of normality, indicating non-normality.
# The Anderson-Darling test also rejects normality, supported by critical values.
# The Jarque-Bera test strongly rejects normality, evident from a high JB statistic and low p-value.
# D'Agostino and Pearson's test further supports non-normality, rejecting the null hypothesis.
# The Kolmogorov-Smirnov test confirms non-normality with a significant KS statistic and low p-value.
# The Lilliefors test also rejects normality at a standard significance level.
# Q-Q plots and frequency histograms visually confirm deviations from normal distribution.
# Given the non-normal distribution, the IQR method is chosen for outlier detection.
# The IQR method is robust against non-normality, ensuring accurate outlier identification.
# In summary, the dataset for "failures" is confirmed to be non-normally distributed.
# Given these findings, the interquartile range (IQR) method is being employed to identify outliers within the dataset. This method is robust to the non-normal distribution and will be utilized to accurately detect any data points that fall outside the established boundaries set by the IQR.
# In conclusion, the dataset for "failures" is confirmed to be non-normally distributed, as evidenced by both statistical tests and graphical analyses.
# Function to detect outliers using IQR method and return column-wise boolean indicators

def find_outliers_iqr(data):
    outliers_mask = pd.Series(index=data.columns, dtype=bool)
    
    for col in data.columns:
        if col in numerical_columns:  # Process only numerical columns
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            col_outliers_mask = (data[col] < lower_bound) | (data[col] > upper_bound)
            outliers_mask[col] = col_outliers_mask.any()  # True if any outliers detected
    
    return outliers_mask

outliers_iqr_mask = find_outliers_iqr(df)
print("Outliers detected using IQR method:")
for col, is_outlier in outliers_iqr_mask.items():
    print(f"{col}: {is_outlier}")


# Function to detect outliers using Z-score method and return column-wise boolean indicators

def find_outliers_zscore(data, threshold=3):
    outliers_mask = pd.Series(index=data.columns, dtype=bool)
    
    for col in data.columns:
        if col in numerical_columns:  # Process only numerical columns
            mean = np.mean(data[col])
            std_dev = np.std(data[col])
            z_scores = np.abs((data[col] - mean) / std_dev)
            col_outliers_mask = z_scores > threshold
            outliers_mask[col] = col_outliers_mask.any()  # True if any outliers detected
    
    return outliers_mask

outliers_zscore_mask = find_outliers_zscore(df)
print("\nOutliers detected using Z-score method:")
for col, is_outlier in outliers_zscore_mask.items():
    print(f"{col}: {is_outlier}")
# Function to remove outliers using IQR method
def remove_outliers_iqr(data):
    cleaned_data = data.copy()
    
    for col in data.columns:
        if col in numerical_columns:  # Process only numerical columns
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            cleaned_data = cleaned_data[(cleaned_data[col] >= lower_bound) & (cleaned_data[col] <= upper_bound)]
    
    return cleaned_data

cleaned_data_iqr = remove_outliers_iqr(df)
print("DataFrame after removing outliers using IQR method:")
print(cleaned_data_iqr)

# Function to remove outliers using Z-score method
def remove_outliers_zscore(data, threshold=3):
    cleaned_data = data.copy()
    
    for col in data.columns:
        if col in numerical_columns:  # Process only numerical columns
            mean = np.mean(data[col])
            std_dev = np.std(data[col])
            z_scores = np.abs((data[col] - mean) / std_dev)
            cleaned_data = cleaned_data[z_scores <= threshold]
    
    return cleaned_data

cleaned_data_zscore = remove_outliers_zscore(df)
print("\nDataFrame after removing outliers using Z-score method:")
print(cleaned_data_zscore)

# Exploytary Data Analysis
import seaborn as sns
import matplotlib.pyplot as plt

numeric_data = df[numerical_columns]

# Compute pairwise correlation of numeric columns
correlation_matrix = numeric_data.corr()

# Plotting correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
            fmt=".2f", square=True)
plt.title('Correlation Matrix of Numeric Features')
plt.show()

# Pairplot of numeric features
sns.pairplot(df[numerical_columns], diag_kind='kde')
plt.suptitle('Pairplot of Numeric Features', y=1.02)
plt.show()
df.head()
print(list(df.columns))
df['GPA'] = df['G3'] / 5  # Since G3 ranges from 0 to 20
# Create new column 'pass/fail' based on GPA condition
df['pass/fail'] = df['G3'].apply(lambda x: 'pass' if x >= 12 else 'fail')

df.head()
df['pass/fail'].value_counts()
df.head()
df.shape
import matplotlib.pyplot as plt
import pandas as pd

# Assuming df, pass/fail column, and GPA column are already defined as per your previous discussions

# Exclude columns that are not needed for plotting
columns_to_plot = [col for col in df.columns if col not in ['pass', 'G3', 'pass/fail', 'GPA']]

# Calculate number of rows and columns for subplot grid
num_cols = 2  # Number of columns in subplot layout
num_rows = (len(columns_to_plot) + 1) // num_cols  # Calculate number of rows needed

# Adjust figure size based on number of subplots
fig_width = 15
fig_height = num_rows * 5  # Adjust height based on number of rows

plt.figure(figsize=(fig_width, fig_height))

# Iterate through each column and plot
for i, col in enumerate(columns_to_plot):
    plt.subplot(num_rows, num_cols, i + 1)
    pass_fail_cross = pd.crosstab(index=df[col], columns=df['pass/fail'])
    pass_fail_cross.plot(kind='bar', stacked=True, color=['red', 'green'], ax=plt.gca(), legend=None)
    plt.title(f'Pass/Fail distribution by {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.grid(False)
    plt.tight_layout(pad=3.0)  # Adjust spacing between subplots

# Adjust layout and display the plot
plt.tight_layout()
plt.legend(['Fail', 'Pass'], loc='upper right')
plt.show()

# Iterate through each column
for column in df.columns:
    # Get unique values in the column
    unique_values = df[column].unique()
    
    # Print the column name and its unique values
    print(f"Unique values in {column} column:")
    print(unique_values)
    print()  # Optional: for separating outputs of different columns
df.head()
list(df.columns)
df.to_csv('Data_sets/filtered_data.csv', index=False)
# Loading and Working with the Filtered Datasets and Analysis of the data
import pandas as pd
data=pd.read_csv('Data_sets/filtered_data.csv')
data.head(60)
counts = data['pass/fail'].value_counts()
counts
data.columns
# Display the first few rows and all columns
pd.set_option('display.max_columns', None)  # This will display all columns
print("First few rows of data:")
print(data.head())

data.drop(columns=['school'],axis=1,inplace=True)
data.head()

numerical_cols=data.select_dtypes(exclude=['category','object']).columns
category_cols=data.select_dtypes(include=['category','object']).columns
numerical_cols
category_cols
for col in category_cols:
    unique_values=data[col].unique()
    print(f"unique values in '{col}' column:")
    for value in unique_values:
        print(value)
    print()
data.head()
# Drop numerical columns from data
data_categorical = data.drop(columns=numerical_cols)

# Perform one-hot encoding on categorical columns
encoded_data = pd.get_dummies(data_categorical, columns=['sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason',
       'guardian', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery',
       'higher', 'internet', 'romantic'])

encoded_data.head()
from sklearn.preprocessing import OneHotEncoder

# Drop numerical columns from the data
data_categorical = data.drop(columns=numerical_cols)

# Initialize the OneHotEncoder
encoder = OneHotEncoder(sparse=False, drop='first')
columns=['sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason',
       'guardian', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery',
       'higher', 'internet', 'romantic']
# Fit and transform the categorical columns
encoded_data = encoder.fit_transform(data_categorical[columns])
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Assuming encoded_data is already created from one-hot encoding
# numerical_cols should be defined earlier as numerical columns from your dataset

# Pipeline for numerical columns
numerical_pipeline = Pipeline([
    ('scaler', StandardScaler())
])

# Transform numerical columns
numerical_data = numerical_pipeline.fit_transform(data[numerical_cols])

# Convert transformed numerical data back to DataFrame
numerical_data_df = pd.DataFrame(numerical_data, columns=numerical_cols)

# Combine numerical and categorical data
final_data = pd.concat([encoded_data, numerical_data_df], axis=1)

# Now final_data contains all your processed data ready for modeling


final_data.head(30)
final_data.columns
# Machine Learning Model Implementations 
### Classification: Categorizing data into predefined classes (e.g., spam detection in emails, image recognition).

### Regression: Predicting a continuous value based on input data (e.g., predicting house prices, stock prices).

### Clustering: Grouping similar data points together without predefined labels (e.g., customer segmentation, topic modeling).

### Dimensionality Reduction: Reducing the number of features while retaining essential information (e.g., PCA for feature reduction, visualization).

### Recommendation Systems: Suggesting items to users based on preferences and behavior (e.g., Netflix recommendations, product suggestions on e-commerce sites).

### Anomaly Detection: Identifying outliers or unusual patterns in data (e.g., fraud detection, network security).

### Natural Language Processing (NLP): Analyzing and generating human language (e.g., sentiment analysis, language translation, chatbots).

### Computer Vision: Interpreting and understanding visual information from the world (e.g., object detection, facial recognition).

### Reinforcement Learning: Training models to make decisions by rewarding desired behaviors and punishing undesired ones (e.g., game playing, robotic control).

### Generative Models: Creating new data samples similar to a given dataset (e.g., GANs for image generation, text generation).

### These implementations cover a wide range of applications across various domains, leveraging different types of data and problem-solving approaches.
# Logistic Regression
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model

# Extract features (X) and target variable (y)
X = final_data.drop('pass/fail', axis=1)
y = final_data['pass/fail']

# Convert target variable to numerical (0 and 1)
y = y.map({'fail': 0, 'pass': 1})
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                    random_state=42)

# Initialize logistic regression model
model = LogisticRegression()

# Fit the model
model.fit(X_train, y_train)

# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')

# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Calculate ROC curve and AUC score for test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class
fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
plt.figure(figsize=(12, 8))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

# Calculate Precision-Recall curve and F1 Score curve for test set
precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precision * recall) / (precision + recall)

# Plot Precision-Recall curve
plt.figure(figsize=(12, 8))
plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.grid(True)
plt.show()

# Plot F1 Score curve
plt.figure(figsize=(12, 8))
plt.plot(pr_thresholds, f1_scores[:-1], color='green', lw=2, label='F1 Score Curve')
plt.xlabel('Threshold')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve')
plt.legend(loc='lower left')
plt.grid(True)
plt.show()

# Save the model to a folder named 'ML_MODEL'
if not os.path.exists('ML_MODEL'):
    os.makedirs('ML_MODEL')

model_path = 'ML_MODEL/logistic_regression_model.pkl'
joblib.dump(model, model_path)
print(f'Model saved at {model_path}')

# Decision Tree
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model
# Initialize Decision Tree classifier
model = DecisionTreeClassifier(random_state=42)

# Fit the model
model.fit(X_train, y_train)
# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')

# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Calculate ROC curve and AUC score for test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class
fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
plt.figure(figsize=(12, 8))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

# Calculate Precision-Recall curve and F1 Score curve for test set
precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precision * recall) / (precision + recall)

# Plot Precision-Recall curve
plt.figure(figsize=(12, 8))
plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.grid(True)
plt.show()

# Plot F1 Score curve
plt.figure(figsize=(12, 8))
plt.plot(pr_thresholds, f1_scores[:-1], color='green', lw=2, label='F1 Score Curve')
plt.xlabel('Threshold')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve')
plt.legend(loc='lower left')
plt.grid(True)
plt.show()

# Save the model to a folder named 'ML_MODEL'
if not os.path.exists('ML_MODEL'):
    os.makedirs('ML_MODEL')

model_path = 'ML_MODEL/decision_tree_model.pkl'
joblib.dump(model, model_path)
print(f'Model saved at {model_path}')

!pip install graphviz pydotplus
### To install Graphviz within Anaconda, use the following command: in the anaconda prompt
### "conda install python-graphviz"
### Add Graphviz to PATH:

### Locate the Graphviz installation directory.
### Open the Environment Variables settings:
### Search for "Environment Variables" in the Windows search bar.
### Click on "Edit the system environment variables."
### In the System Properties window, click on the "Environment Variables" button.
### In the "System variables" section, find and select the Path variable, then click "Edit."
### Add a new entry for the Graphviz bin directory.
### Click "OK" to save changes.

### Verify PATH Update:
### Open a new command prompt and run dot -V again to ensure the PATH update was successful.
import graphviz
from sklearn.tree import export_graphviz
from IPython.display import display

# Export the tree to a dot file
dot_data = export_graphviz(model, out_file=None, 
                           feature_names=X.columns,
                           class_names=['Fail', 'Pass'],
                           filled=True, rounded=True, special_characters=True)

# Create a graph from dot file
graph = graphviz.Source(dot_data)

# Display the tree
display(graph)

from sklearn import tree
import matplotlib.pyplot as plt

# Plot the Decision Tree
plt.figure(figsize=(20,10))
tree.plot_tree(model, 
               feature_names=X.columns,
               class_names=['Fail', 'Pass'],
               filled=True, 
               rounded=True, 
               fontsize=12)
plt.show()


# Gaussian Naive Baye's 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model

# Initialize Gaussian Naive Bayes classifier
model = GaussianNB()

# Fit the model
model.fit(X_train, y_train)
# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
y_test_prob = model.predict_proba(X_test)[:, 1]

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')
# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Calculate ROC curve
fpr, tpr, _ = roc_curve(y_test, y_test_prob)
roc_auc = roc_auc_score(y_test, y_test_prob)

# Plot ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc='lower right')
plt.show()

# Calculate Precision-Recall curve
precision, recall, _ = precision_recall_curve(y_test, y_test_prob)
average_precision = roc_auc_score(y_test, y_test_prob)

# Plot Precision-Recall Curve
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2, label=f'Precision-Recall curve (area = {average_precision:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.show()

# Get probability estimates for the test set
y_scores_gnb = model.predict_proba(X_test)[:, 1]  # Probability of positive class

# Calculate precision, recall, and thresholds
precision_gnb, recall_gnb, thresholds_gnb = precision_recall_curve(y_test, y_scores_gnb)

# Calculate F1 scores for each threshold
f1_scores_gnb = 2 * (precision_gnb * recall_gnb) / (precision_gnb + recall_gnb + 1e-10)

# Plot F1 Score Curve
plt.figure(figsize=(10, 6))
plt.plot(thresholds_gnb, f1_scores_gnb[:-1], label='Gaussian Naive Bayes', color='blue')

plt.xlabel('Threshold')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve for Gaussian Naive Bayes')
plt.legend()
plt.grid(True)
plt.show()
# Save the model to a file
model_filename = 'ML_MODEL/gaussian_naive_bayes_model.pkl'
joblib.dump(model, model_filename)
print(f'Model saved as {model_filename}')

# Random Forest Classifier
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model

# Initialize Random Forest classifier
model = RandomForestClassifier(n_estimators=100,random_state=42)

# Fit the model
model.fit(X_train, y_train)

# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')

# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix (optional)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Calculate ROC curve and AUC score for test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc:.2f}')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()

# Save the model to a folder named 'ML_MODEL'
if not os.path.exists('ML_MODEL'):
    os.makedirs('ML_MODEL')



# Calculate Precision-Recall curve
precision, recall, _ = precision_recall_curve(y_test, y_prob)
average_precision = roc_auc_score(y_test, y_prob)

# Plot Precision-Recall Curve
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2, label=f'Precision-Recall curve (area = {average_precision:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.show()


# Calculate Precision-Recall and F1-Score for Random Forest
precision_forest, recall_forest, thresholds_forest = precision_recall_curve(y_test, y_prob)
f1_scores_forest = 2 * (precision_forest * recall_forest) / (precision_forest + recall_forest)

# Plot F1-Score Curve
plt.figure(figsize=(10, 6))


# Plot for Random Forest
plt.plot(thresholds_forest, f1_scores_forest[:-1], label='Random Forest', color='green')

plt.xlabel('Threshold')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve')
plt.legend()
plt.grid(True)
plt.show()

model_path = 'ML_MODEL/random_forest_model.pkl'
joblib.dump(model, model_path)
print(f'Model saved at {model_path}')

from sklearn.tree import export_graphviz
import graphviz

# Extract a single decision tree from the random forest
# Note: Random forests contain multiple trees; here we use the first one
tree = model.estimators_[0]

# Export the decision tree to a DOT file
dot_data = export_graphviz(
    tree,
    out_file=None,
    feature_names=X.columns,
    class_names=['Fail', 'Pass'],
    filled=True,
    rounded=True,
    special_characters=True
)

# Create a graph from the DOT file
graph = graphviz.Source(dot_data)

# Render and display the graph
graph.render('random_forest_tree', format='png', cleanup=False)
graph

# GradientBosting Algorithm
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model

# Initialize Gradient Boosting classifier
model = GradientBoostingClassifier(random_state=42)

# Fit the model
model.fit(X_train, y_train)

# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')

# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix (optional)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Calculate ROC curve and AUC score for test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc:.2f}')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

# Predict probabilities for the test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class

# Calculate precision and recall
precision, recall, _ = precision_recall_curve(y_test, y_prob)

# Plot Precision-Recall Curve
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.show()

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

# Predict probabilities for the test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class

# Calculate precision, recall, and F1 scores
precision, recall, _ = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)

# Plot F1 Score Curve
plt.figure(figsize=(8, 6))
plt.plot(recall, f1_scores, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve')
plt.show()

import joblib
import os

# Define model save path
model_path = 'ML_MODEL/gradient_boosting_model.pkl'

# Create directory if it does not exist
os.makedirs(os.path.dirname(model_path), exist_ok=True)

# Save the model
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model

# Initialize SVM classifier
model = SVC(kernel='rbf', random_state=42, probability=True)

# Fit the model
model.fit(X_train, y_train)
# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')

# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix (optional)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Calculate ROC curve and AUC score for test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc:.2f}')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()

# Save the model to a folder named 'ML_MODEL'
if not os.path.exists('ML_MODEL'):
    os.makedirs('ML_MODEL')

model_path = 'ML_MODEL/svm_model.pkl'
joblib.dump(model, model_path)
print(f'Model saved at {model_path}')
# Plot Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.show()

# Plot F1 Score Curve
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
plt.figure(figsize=(8, 6))
plt.plot(recall, f1_scores, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve')
plt.show()

# Save the model
model_path = 'ML_MODEL/svc_model.pkl'
os.makedirs(os.path.dirname(model_path), exist_ok=True)
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")
# K-NN Algorithm
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model

# Initialize KNN classifier
model = KNeighborsClassifier()

# Fit the model
model.fit(X_train, y_train)
# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')

# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix (optional)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Calculate ROC curve and AUC score for test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc:.2f}')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()


# Plot Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.show()
# Plot F1 Score Curve
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
plt.figure(figsize=(8, 6))
plt.plot(recall, f1_scores, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve')
plt.show()
# Save the model to a folder named 'ML_MODEL'
if not os.path.exists('ML_MODEL'):
    os.makedirs('ML_MODEL')

model_path = 'ML_MODEL/knn_model.pkl'
joblib.dump(model, model_path)
print(f'Model saved at {model_path}')
# MLP Classifier
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib  # For saving the model

# Initialize MLP classifier
model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)

# Fit the model
model.fit(X_train, y_train)
# Predict on training and test sets
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f'Training Accuracy: {train_accuracy:.2f}')
print(f'Testing Accuracy: {test_accuracy:.2f}')

# Generate confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print('Confusion Matrix:')
print(cm)

# Plot confusion matrix (optional)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Class 0', 'Class 1'], yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Calculate ROC curve and AUC score for test set
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc:.2f}')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()


# Plot Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.show()
# Plot F1 Score Curve
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
plt.figure(figsize=(8, 6))
plt.plot(recall, f1_scores, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('F1 Score')
plt.title('F1 Score Curve')
plt.show()

# Save the model to a folder named 'ML_MODEL'
if not os.path.exists('ML_MODEL'):
    os.makedirs('ML_MODEL')

model_path = 'ML_MODEL/mlp_model.pkl'
joblib.dump(model, model_path)
print(f'Model saved at {model_path}')
