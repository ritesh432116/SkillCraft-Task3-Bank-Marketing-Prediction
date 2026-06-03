# 1. Libraries Import karna
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 2. Dataset Load karna (Direct URL se)
url = "https://raw.githubusercontent.com/skathirmani/datasets/main/bank-full.csv"
df = pd.read_csv(url, sep=';')

# Pehle 5 rows dekhne ke liye
print("Dataset ke pehle 5 rows:")
df.head()
# 1. Missing values check karna
print("Missing values ki sankhya:", df.isnull().sum().sum())

# 2. Text columns ko numbers mein convert karna
le = LabelEncoder()
categorical_cols = df.select_dtypes(include=['object']).columns

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# 3. Features (X) aur Target (y) alag karna
X = df.drop(columns=['y']) # 'y' ke alawa sab features hain
y = df['y']                # 'y' hamara target hai (Purchase: Yes/No)

print("\nData preprocessing complete ho gayi hai!")
# 1. Train aur Test data split karna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Decision Tree Classifier banana (max_depth=5 rakha hai taaki tree zyada bada na ho)
clf = DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=42)

# 3. Model ko train karna
clf.fit(X_train, y_train)

print("Model successfully train ho gaya hai!")
# 1. Test data par predict karna
y_pred = clf.predict(X_test)

# 2. Accuracy print karna
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 3. Confusion Matrix ka Graph banana
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Purples', 
            xticklabels=['No Purchase', 'Purchase'], yticklabels=['No Purchase', 'Purchase'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()

# 4. Decision Tree ka Graph banana aur save karna
plt.figure(figsize=(20,10))
plot_tree(clf, feature_names=X.columns, class_names=['No', 'Yes'], filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree Structure")
plt.savefig('decision_tree_result.png', dpi=300) # Yeh image aapke laptop me save ho jayegi
plt.show()
import matplotlib.pyplot as plt

# Sahi accuracy score jo aapka aaya hai
accuracy = 0.8849

# Plotting the bar chart
plt.figure(figsize=(5, 6))
plt.bar(["Model Accuracy"], [accuracy], color='#6a0dad', width=0.4) # Purple color taaki confusion matrix se match kare

# Labels aur Title
plt.ylabel('Score (0 to 1)', fontsize=12)
plt.title("Decision Tree Model Accuracy", fontsize=14, fontweight='bold', pad=15)
plt.ylim(0, 1.0) # Scale ko 0 se 1 tak rakhne ke liye

# Bar ke upar 88.49% text likhne ke liye
plt.text(0, accuracy + 0.02, f"{accuracy * 100:.2f}%", ha='center', va='bottom', fontsize=13, fontweight='bold', color='black')

# Gridlines line set karne ke liye (Optional but looks professional)
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Graph ko save karne ke liye
plt.savefig('task3_accuracy_chart.png', dpi=300, bbox_inches='tight')
plt.show()