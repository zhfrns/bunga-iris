import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load dataset
df = pd.read_csv('Iris.csv')

# Drop kolom Id karena tidak digunakan untuk prediksi
df.drop('Id', axis=1, inplace=True)

# Memisahkan atribut (X) dan label (y)
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y = df['Species']

# Membuat dan melatih model
model = KNeighborsClassifier(n_neighbors=6)
model.fit(X, y)

# Menyimpan model
joblib.dump(model, 'knn_model.sav')