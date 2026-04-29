# 🌾 Data Preprocessing - Step by Step Practical Guide

## Complete Step-by-Step Instructions for Your Crop Recommendation System

---

## **PART A: MISSING VALUES IMPUTATION (5 Methods)**

### **Step 1: Import Libraries**
```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load your data
df = pd.read_csv('dataset/Crop_Recommendation_12_Crops_Small_600Rows.csv')
print(df.head())
```

---

### **METHOD 1️⃣ MEAN IMPUTATION - For Rainfall**

**Step 1: Check for missing values**
```python
print(df['rainfall'].isnull().sum())  # How many missing?
print(f"Missing: {df['rainfall'].isnull().sum()} out of {len(df)}")
```

**Step 2: Calculate the mean**
```python
rainfall_mean = df['rainfall'].mean()
print(f"Mean rainfall: {rainfall_mean:.2f}")
```

**Step 3: Fill missing values with mean**
```python
df['rainfall'] = df['rainfall'].fillna(rainfall_mean)
print("✓ All missing rainfall values filled!")
```

**Step 4: Verify**
```python
print(df['rainfall'].isnull().sum())  # Should be 0
print(df['rainfall'].head(10))
```

---

### **METHOD 2️⃣ MEDIAN IMPUTATION - For Temperature**

**Step 1: Check missing temperature values**
```python
print(f"Missing temperature: {df['temperature'].isnull().sum()}")
```

**Step 2: Calculate the median**
```python
temp_median = df['temperature'].median()
print(f"Median temperature: {temp_median:.2f}°C")
```

**Step 3: Fill missing values with median**
```python
df['temperature'] = df['temperature'].fillna(temp_median)
print("✓ Temperature filled with median!")
```

**Step 4: Verify**
```python
print(df['temperature'].isnull().sum())  # Should be 0
print(df['temperature'].describe())
```

---

### **METHOD 3️⃣ MODE IMPUTATION - For Crop (Categorical)**

**Step 1: Check missing crop values**
```python
print(f"Missing crops: {df['label'].isnull().sum()}")
```

**Step 2: Find the most frequent crop (mode)**
```python
crop_mode = df['label'].mode()[0]
print(f"Most common crop: {crop_mode}")
```

**Step 3: Fill missing values with mode**
```python
df['label'] = df['label'].fillna(crop_mode)
print("✓ Crop filled with mode!")
```

**Step 4: Verify and see distribution**
```python
print(df['label'].value_counts())
print(df['label'].isnull().sum())  # Should be 0
```

---

### **METHOD 4️⃣ FORWARD FILL (ffill) - Time Series Data**

**Step 1: Apply forward fill**
```python
df['rainfall'] = df['rainfall'].fillna(method='ffill')
```

**Step 2: Fill remaining NaNs at the beginning with backward fill**
```python
df['rainfall'] = df['rainfall'].fillna(method='bfill')
print("✓ Forward fill applied!")
```

---

### **METHOD 5️⃣ INTERPOLATION - Linear Smooth Filling**

**Step 1: Apply linear interpolation**
```python
df['temperature'] = df['temperature'].interpolate(method='linear')
```

**Step 2: Handle remaining edge NaNs**
```python
df['temperature'] = df['temperature'].fillna(method='bfill').fillna(method='ffill')
print("✓ Interpolation applied!")
```

---

## **PART B: REMOVING DUPLICATES (4 Methods)**

### **Preparation: Create sample data with duplicates**
```python
# Add some duplicate rows for testing
df_with_dupes = pd.concat([df, df.iloc[[10, 20, 30]]], ignore_index=True)
print(f"Rows with duplicates: {len(df_with_dupes)}")
print(f"Duplicate count: {df_with_dupes.duplicated().sum()}")
```

---

### **METHOD 1️⃣ EXACT MATCH DUPLICATES - drop_duplicates()**

**Step 1: Identify duplicates**
```python
print(f"Duplicate rows: {df_with_dupes.duplicated().sum()}")
```

**Step 2: Remove all exact duplicates**
```python
df_clean = df_with_dupes.drop_duplicates()
print(f"Rows before: {len(df_with_dupes)}")
print(f"Rows after: {len(df_clean)}")
print(f"Removed: {len(df_with_dupes) - len(df_clean)}")
```

**Step 3: Verify**
```python
print(f"Remaining duplicates: {df_clean.duplicated().sum()}")  # Should be 0
```

---

### **METHOD 2️⃣ KEEP FIRST or KEEP LAST**

**Keep First (removes subsequent duplicates):**
```python
df_keep_first = df_with_dupes.drop_duplicates(keep='first')
print(f"After keep='first': {len(df_keep_first)} rows")
```

**Keep Last (removes earlier duplicates):**
```python
df_keep_last = df_with_dupes.drop_duplicates(keep='last')
print(f"After keep='last': {len(df_keep_last)} rows")
```

---

### **METHOD 3️⃣ COLUMN-SPECIFIC DUPLICATES**

**Step 1: Check duplicates in specific columns**
```python
duplicates_npk = df_with_dupes.duplicated(subset=['N', 'P', 'K'], keep=False)
print(f"Rows with duplicate N,P,K: {duplicates_npk.sum()}")
```

**Step 2: Remove based on specific columns**
```python
df_clean_npk = df_with_dupes.drop_duplicates(subset=['N', 'P', 'K'], keep='first')
print(f"Rows after removing NPK duplicates: {len(df_clean_npk)}")
```

---

### **METHOD 4️⃣ IDENTIFY AND INSPECT DUPLICATES**

**Step 1: Find all duplicate rows**
```python
duplicate_mask = df_with_dupes.duplicated(keep=False)
duplicate_rows = df_with_dupes[duplicate_mask]
print(f"All duplicate rows:")
print(duplicate_rows)
```

**Step 2: Get statistics**
```python
print(f"Total rows: {len(df_with_dupes)}")
print(f"Duplicate rows: {len(duplicate_rows)}")
print(f"Duplication rate: {(len(duplicate_rows)/len(df_with_dupes)*100):.1f}%")
```

---

## **PART C: LABEL ENCODING (5 Methods)**

### **Preparation: Check unique crops**
```python
unique_crops = df['label'].unique()
print(f"Unique crops: {len(unique_crops)}")
print(unique_crops)
```

---

### **METHOD 1️⃣ MANUAL DICTIONARY MAPPING**

**Step 1: Create encoding dictionary**
```python
crop_mapping = {
    'rice': 0,
    'maize': 1,
    'chickpea': 2,
    'kidneybeans': 3,
    'pigeonpeas': 4,
    'mothbeans': 5,
    'mungbean': 6,
    'blackgram': 7,
    'lentil': 8,
    'pomegranate': 9,
    'banana': 10,
    'mango': 11
}
print(crop_mapping)
```

**Step 2: Apply mapping**
```python
df['label_encoded'] = df['label'].map(crop_mapping)
```

**Step 3: Verify results**
```python
print("Original → Encoded:")
print(df[['label', 'label_encoded']].head(10))
print("\nEncoded distribution:")
print(df['label_encoded'].value_counts().sort_index())
```

---

### **METHOD 2️⃣ SCIKIT-LEARN LABELENCODER**

**Step 1: Create LabelEncoder**
```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
```

**Step 2: Fit and transform**
```python
df['label_encoded'] = le.fit_transform(df['label'])
```

**Step 3: See the encoding**
```python
print("LabelEncoder mapping:")
for original, encoded in zip(le.classes_, le.transform(le.classes_)):
    print(f"  {original:15} → {encoded}")
```

**Step 4: Verify**
```python
print(df[['label', 'label_encoded']].head(10))
```

**Step 5: Reverse transform (decode)**
```python
encoded_sample = [0, 1, 2, 0, 1]
decoded = le.inverse_transform(encoded_sample)
print(f"Encoded: {encoded_sample}")
print(f"Decoded: {list(decoded)}")
```

---

### **METHOD 3️⃣ CUSTOM ORDER ENCODING**

**Step 1: Define custom order (by importance/value)**
```python
custom_order = {
    'rice': 10,
    'maize': 20,
    'chickpea': 30,
    'mango': 100,
    'banana': 90
    # Add all crops
}
```

**Step 2: Apply custom encoding**
```python
df['label_encoded'] = df['label'].map(custom_order)
```

**Step 3: Verify**
```python
print("Custom encoding:")
print(df[['label', 'label_encoded']].head(10))
```

---

### **METHOD 4️⃣ FREQUENCY ENCODING**

**Step 1: Calculate frequency**
```python
freq_mapping = df['label'].value_counts(normalize=True).to_dict()
print("Frequency mapping:")
print(freq_mapping)
```

**Step 2: Apply frequency encoding**
```python
df['label_encoded'] = df['label'].map(freq_mapping)
```

**Step 3: Verify**
```python
print("Frequency encoded:")
print(df[['label', 'label_encoded']].head(10))
print(f"Range: [{df['label_encoded'].min():.3f} - {df['label_encoded'].max():.3f}]")
```

---

### **METHOD 5️⃣ HASH ENCODING**

**Step 1: Create hash function**
```python
import hashlib

def hash_encode(value, modulo=100):
    hash_obj = hashlib.md5(str(value).encode())
    hash_int = int(hash_obj.hexdigest(), 16)
    return hash_int % modulo
```

**Step 2: Create hash mapping**
```python
hash_mapping = {crop: hash_encode(crop, modulo=100) for crop in df['label'].unique()}
print("Hash mapping:")
print(hash_mapping)
```

**Step 3: Apply hash encoding**
```python
df['label_encoded'] = df['label'].map(hash_mapping)
```

**Step 4: Verify**
```python
print("Hash encoded:")
print(df[['label', 'label_encoded']].head(10))
```

---

## **FINAL COMPLETE PRACTICAL CODE**

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import hashlib

# 1️⃣ LOAD DATA
df = pd.read_csv('dataset/Crop_Recommendation_12_Crops_Small_600Rows.csv')
print("Original data:")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"Missing values:\n{df.isnull().sum()}")

# 2️⃣ HANDLE MISSING VALUES
# Mean for rainfall
df['rainfall'] = df['rainfall'].fillna(df['rainfall'].mean())

# Median for temperature
df['temperature'] = df['temperature'].fillna(df['temperature'].median())

# Mode for crop
df['label'] = df['label'].fillna(df['label'].mode()[0])

print("\n✓ Missing values filled!")
print(f"Remaining missing:\n{df.isnull().sum()}")

# 3️⃣ REMOVE DUPLICATES
df = df.drop_duplicates()
print(f"\n✓ Duplicates removed!")
print(f"Final shape: {df.shape}")

# 4️⃣ ENCODE LABELS
le = LabelEncoder()
df['label_encoded'] = le.fit_transform(df['label'])

print("\n✓ Label encoding done!")
print("Encoding:")
for orig, enc in zip(le.classes_, le.transform(le.classes_)):
    print(f"  {orig:15} → {enc}")

# 5️⃣ SAVE CLEANED DATA
df.to_csv('cleaned_data.csv', index=False)
print("\n✓ Cleaned data saved to 'cleaned_data.csv'")
print(f"\nFinal dataset:\n{df.head()}")
```

---

## **SUMMARY TABLE**

| Step | Method | Code | Purpose |
|------|--------|------|---------|
| 1 | Load Data | `pd.read_csv('file.csv')` | Get your dataset |
| 2 | Mean Imputation | `df['col'].fillna(df['col'].mean())` | Fill numbers with average |
| 3 | Median Imputation | `df['col'].fillna(df['col'].median())` | Fill with middle value |
| 4 | Mode Imputation | `df['col'].fillna(df['col'].mode()[0])` | Fill categories |
| 5 | Remove Duplicates | `df.drop_duplicates()` | Keep only unique rows |
| 6 | Label Encode | `LabelEncoder().fit_transform(df['col'])` | Convert categories to numbers |
| 7 | Save | `df.to_csv('output.csv')` | Export cleaned data |

---

## **Quick Reference - Copy & Paste Ready**

### All Methods in One Run:
```python
# Load
df = pd.read_csv('dataset/Crop_Recommendation_12_Crops_Small_600Rows.csv')

# Impute Missing Values
df['rainfall'].fillna(df['rainfall'].mean(), inplace=True)
df['temperature'].fillna(df['temperature'].median(), inplace=True)  
df['label'].fillna(df['label'].mode()[0], inplace=True)

# Remove Duplicates
df.drop_duplicates(inplace=True)

# Encode Labels
le = LabelEncoder()
df['label'] = le.fit_transform(df['label'])

# Save
df.to_csv('cleaned_data.csv', index=False)
print("✓ Preprocessing complete!")
```

---

**Now you have everything to do it practically! Follow these steps and run the code in Jupyter Notebook.**
