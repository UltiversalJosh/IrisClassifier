import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

iris = load_iris()
X = iris.data      # shape (150, 4)
y = iris.target    # shape (150,)
print(iris.feature_names, iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Predictions:", y_pred[:5])
print("True labels:", y_test[:5])

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
# === STEP 8: SAVE OUTPUTS ===


# make outputs folder
Path("outputs").mkdir(exist_ok=True)

# save model
joblib.dump(model, "outputs/model.joblib")

# save confusion matrix image
#cm = confusion_matrix(y_test, y_pred) 
#print (cm)

confusion_matrix = confusion_matrix(y_test, y_pred)
print(confusion_matrix)
cm_display = ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = iris.target_names)

# plot
cm_display.plot()
plt.title("Confusion Matrix")

# save BEFORE show/close
plt.savefig("outputs/confusion_matrix.png")

# show (optional)
plt.show()

# close
plt.close()
