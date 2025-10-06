import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import joblib

def main():
    # 1. Load dataset
    df = pd.read_csv('dataset/data_balita.csv')
    print("Dataset loaded. Shape:", df.shape)

    # 2. Preprocessing
    le_gender = LabelEncoder()
    df['Jenis Kelamin'] = le_gender.fit_transform(df['Jenis Kelamin'])
    df['Stunting'] = df['Status Gizi'].apply(lambda x: 1 if x in ['stunted', 'severely stunted'] else 0)
    X = df[['Umur (bulan)', 'Jenis Kelamin', 'Tinggi Badan (cm)']]
    y = df['Stunting']
    print("Preprocessing done. Target distribution:", y.value_counts().to_dict())

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Data split done. Train shape:", X_train.shape, "Test shape:", X_test.shape)

    # 4. Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, 'dataset/random_forest_model.pkl')
    print("Model trained and saved.")

    # 5. Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"\nEvaluasi Model:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(report)

if __name__ == "__main__":
    main()