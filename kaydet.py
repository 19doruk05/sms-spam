import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# 1. Veriyi oku
df = pd.read_csv("spam.csv", sep='\t', header=None, names=['label', 'text'])
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 2. TF-IDF
vectorizer = TfidfVectorizer(lowercase=True, stop_words='english', max_features=3000)
X = vectorizer.fit_transform(df['text']).toarray()
y = df['label']

# 3. Veriyi böl
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. ANN modeli
model_ann = Sequential([
    Dense(512, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.5),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
model_ann.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=['accuracy'])

model_ann.fit(X_train, y_train, epochs=10, batch_size=32,
              validation_split=0.2, verbose=1)

# 5. KAYDET
model_ann.save("spam_model.h5")
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model 'spam_model.h5' olarak kaydedildi.")
print("✅ Vectorizer 'vectorizer.pkl' olarak kaydedildi.")
print("Artık 'streamlit run arayuz.py' komutunu çalıştırabilirsin!")
