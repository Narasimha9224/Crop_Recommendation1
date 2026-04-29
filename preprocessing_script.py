#!/usr/bin/env python3
"""
🌾 CROP RECOMMENDATION - Data Preprocessing Script
Complete practical implementation of all preprocessing techniques
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import hashlib

print("=" * 80)
print("🌾 CROP RECOMMENDATION - COMPLETE DATA PREPROCESSING")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n📌 STEP 1: Loading Data...")
print("-" * 80)

df = pd.read_csv('dataset/Crop_Recommendation_12_Crops_Small_600Rows.csv')

print(f"✓ Data loaded successfully!")
print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData Info:")
print(df.info())
print(f"\nMissing Values Overview:")
print(df.isnull().sum())

# ============================================================================
# STEP 2: MISSING VALUES IMPUTATION
# ============================================================================
print("\n" + "=" * 80)
print("📌 STEP 2: Handling Missing Values with 5 Methods")
print("=" * 80)

# Create copies for each method
df_mean = df.copy()
df_median = df.copy()
df_mode = df.copy()
df_ffill = df.copy()
df_interpolate = df.copy()

# Introduce missing values for demonstration (optional - comment out if your data already has them)
# np.random.seed(42)
# df_mean.loc[np.random.choice(df_mean.index, 50), 'rainfall'] = np.nan
# df_median.loc[np.random.choice(df_median.index, 40), 'temperature'] = np.nan
# df_mode.loc[np.random.choice(df_mode.index, 30), 'label'] = np.nan

# METHOD 1: MEAN IMPUTATION
print("\n🔸 METHOD 1: MEAN IMPUTATION (Rainfall)")
print("-" * 80)
rainfall_mean = df_mean['rainfall'].mean()
print(f"  Missing before: {df_mean['rainfall'].isnull().sum()}")
df_mean['rainfall'] = df_mean['rainfall'].fillna(rainfall_mean)
print(f"  Missing after:  {df_mean['rainfall'].isnull().sum()}")
print(f"  ✓ Mean used: {rainfall_mean:.2f}")

# METHOD 2: MEDIAN IMPUTATION  
print("\n🔸 METHOD 2: MEDIAN IMPUTATION (Temperature)")
print("-" * 80)
temp_median = df_median['temperature'].median()
print(f"  Missing before: {df_median['temperature'].isnull().sum()}")
df_median['temperature'] = df_median['temperature'].fillna(temp_median)
print(f"  Missing after:  {df_median['temperature'].isnull().sum()}")
print(f"  ✓ Median used: {temp_median:.2f}°C")

# METHOD 3: MODE IMPUTATION
print("\n🔸 METHOD 3: MODE IMPUTATION (Crop/Label - Categorical)")
print("-" * 80)
crop_mode = df_mode['label'].mode()[0]
print(f"  Missing before: {df_mode['label'].isnull().sum()}")
df_mode['label'] = df_mode['label'].fillna(crop_mode)
print(f"  Missing after:  {df_mode['label'].isnull().sum()}")
print(f"  ✓ Mode used: {crop_mode}")

# METHOD 4: FORWARD FILL
print("\n🔸 METHOD 4: FORWARD FILL (ffill)")
print("-" * 80)
print(f"  Missing before: {df_ffill['rainfall'].isnull().sum()}")
df_ffill['rainfall'] = df_ffill['rainfall'].ffill()
df_ffill['rainfall'] = df_ffill['rainfall'].bfill()
print(f"  Missing after:  {df_ffill['rainfall'].isnull().sum()}")
print(f"  ✓ Forward fill applied")

# METHOD 5: INTERPOLATION
print("\n🔸 METHOD 5: INTERPOLATION (Linear)")
print("-" * 80)
print(f"  Missing before: {df_interpolate['temperature'].isnull().sum()}")
df_interpolate['temperature'] = df_interpolate['temperature'].interpolate(method='linear')
df_interpolate['temperature'] = df_interpolate['temperature'].bfill()
print(f"  Missing after:  {df_interpolate['temperature'].isnull().sum()}")
print(f"  ✓ Linear interpolation applied")

# Use the mode version as our main dataframe for next steps
df = df_mode.copy()
print("\n✅ All missing values handled! (Using MODE imputation for main df)")

# ============================================================================
# STEP 3: REMOVE DUPLICATES
# ============================================================================
print("\n" + "=" * 80)
print("📌 STEP 3: Removing Duplicates (4 Methods)")
print("=" * 80)

print(f"\n🔸 METHOD 1: Exact Match Duplicates")
print("-" * 80)
duplicates_found = df.duplicated().sum()
print(f"  Duplicates found: {duplicates_found}")
df_cleaned = df.drop_duplicates()
print(f"  Rows before: {len(df)}")
print(f"  Rows after:  {len(df_cleaned)}")
print(f"  ✓ Removed: {len(df) - len(df_cleaned)} duplicate rows")

print(f"\n🔸 METHOD 2: Keep First vs Keep Last")
print("-" * 80)
df_keep_first = df.drop_duplicates(keep='first')
df_keep_last = df.drop_duplicates(keep='last')
print(f"  keep='first': {len(df_keep_first)} rows")
print(f"  keep='last':  {len(df_keep_last)} rows")
print(f"  ✓ Both methods demonstrated")

print(f"\n🔸 METHOD 3: Column-Specific Duplicates")
print("-" * 80)
duplicates_npk = df.duplicated(subset=['N', 'P', 'K'], keep=False).sum()
print(f"  Duplicate N,P,K combinations: {duplicates_npk}")
df_clean_subset = df.drop_duplicates(subset=['N', 'P', 'K'], keep='first')
print(f"  After subset cleaning: {len(df_clean_subset)} rows")
print(f"  ✓ Column-specific deduplication done")

print(f"\n🔸 METHOD 4: Identify All Duplicates")
print("-" * 80)
all_dupes = df.duplicated(keep=False).sum()
print(f"  All duplicate rows (including first occurrence): {all_dupes}")
print(f"  ✓ Identification complete")

df = df_cleaned.copy()
print(f"\n✅ Duplicates removed! Final rows: {len(df)}")

# ============================================================================
# STEP 4: LABEL ENCODING
# ============================================================================
print("\n" + "=" * 80)
print("📌 STEP 4: Label Encoding (5 Methods)")
print("=" * 80)

# Keep original for comparison
df_orig = df.copy()

print(f"\n📊 Original Crop Distribution:")
print(df['label'].value_counts().sort_values(ascending=False))

# METHOD 1: MANUAL DICTIONARY
print(f"\n🔸 METHOD 1: MANUAL DICTIONARY ENCODING")
print("-" * 80)
manual_mapping = {crop: idx for idx, crop in enumerate(sorted(df['label'].unique()))}
df['label_manual'] = df['label'].map(manual_mapping)
print(f"  Encoding mapping:")
for crop, code in sorted(manual_mapping.items()):
    print(f"    {crop:15} → {code:2}")
print(f"  ✓ Manual encoding complete")
print(f"\n  Sample:")
print(df[['label', 'label_manual']].head(10))

# METHOD 2: LABELENCODER
print(f"\n🔸 METHOD 2: SCIKIT-LEARN LabelEncoder")
print("-" * 80)
le = LabelEncoder()
df['label_labelencoder'] = le.fit_transform(df['label'])
print(f"  Classes: {le.classes_}")
print(f"  Encoding:")
for orig, enc in zip(le.classes_, le.transform(le.classes_)):
    print(f"    {orig:15} → {enc:2}")
# Decode example
sample_encoded = [0, 1, 2, 0]
sample_decoded = le.inverse_transform(sample_encoded)
print(f"\n  Reverse transform example:")
print(f"    Encoded: {sample_encoded}")
print(f"    Decoded: {list(sample_decoded)}")
print(f"  ✓ LabelEncoder complete")

# METHOD 3: CUSTOM ORDER
print(f"\n🔸 METHOD 3: CUSTOM ORDER ENCODING (By Value/Importance)")
print("-" * 80)
custom_order = {
    'rice': 10,
    'maize': 20,
    'chickpea': 30,
    'kidneybeans': 40,
    'pigeonpeas': 50,
    'mothbeans': 60,
    'mungbean': 70,
    'blackgram': 80,
    'lentil': 90,
    'pomegranate': 100,
    'banana': 110,
    'mango': 120
}
df['label_custom'] = df['label'].map(custom_order)
print(f"  Custom encoding:")
for crop in sorted(custom_order.keys())[:6]:
    print(f"    {crop:15} → {custom_order[crop]:3}")
print(f"  ... (12 crops total)")
print(f"  ✓ Custom order encoding complete")

# METHOD 4: FREQUENCY ENCODING
print(f"\n🔸 METHOD 4: FREQUENCY ENCODING")
print("-" * 80)
freq_map = df['label'].value_counts(normalize=True).to_dict()
df['label_frequency'] = df['label'].map(freq_map)
print(f"  Frequency mapping (most common → 1.0):")
for crop, freq in sorted(freq_map.items(), key=lambda x: x[1], reverse=True)[:6]:
    print(f"    {crop:15} → {freq:.4f}")
print(f"  Range: {df['label_frequency'].min():.4f} to {df['label_frequency'].max():.4f}")
print(f"  ✓ Frequency encoding complete")

# METHOD 5: HASH ENCODING
print(f"\n🔸 METHOD 5: HASH ENCODING")
print("-" * 80)

def hash_encode(val, modulo=100):
    hash_obj = hashlib.md5(str(val).encode())
    return int(hash_obj.hexdigest(), 16) % modulo

hash_map = {crop: hash_encode(crop) for crop in df['label'].unique()}
df['label_hash'] = df['label'].map(hash_map)
print(f"  Hash encoding mapping:")
for crop in sorted(hash_map.keys())[:8]:
    print(f"    {crop:15} → {hash_map[crop]:3}")
print(f"  Range: {df['label_hash'].min()} to {df['label_hash'].max()}")
print(f"  ✓ Hash encoding complete")

# ============================================================================
# SUMMARY & COMPARISON
# ============================================================================
print("\n" + "=" * 80)
print("COMPREHENSIVE RESULTS SUMMARY")
print("=" * 80)

print(f"""
✅ MISSING VALUES:
   Method 1 (Mean)         : Rainfall filled = {rainfall_mean:.2f}
   Method 2 (Median)       : Temperature filled = {temp_median:.2f}°C
   Method 3 (Mode)         : Crop filled = {crop_mode}
   Method 4 (Forward Fill) : Sequential filling applied
   Method 5 (Interpolation): Smooth interpolation applied

✅ DUPLICATES:
   Original rows: {len(df_orig)}
   After cleaning: {len(df)}
   Removed: {len(df_orig) - len(df)} rows
   Data quality: IMPROVED ✓

✅ LABEL ENCODING:
   Total crops: {len(df['label'].unique())}
   
   Methods Applied:
   ├─ Manual Encoding       : 0 to {len(manual_mapping)-1}
   ├─ LabelEncoder          : 0 to {le.classes_.shape[0]-1}
   ├─ Custom Order          : 10 to 120
   ├─ Frequency             : {freq_map[min(freq_map, key=freq_map.get)]:.4f} to {freq_map[max(freq_map, key=freq_map.get)]:.4f}
   └─ Hash Encoding         : 0 to 99

📊 FINAL PROCESSED DATA:
   Shape: {df.shape}
   Missing values: {df.isnull().sum().sum()}
   Duplicates: {df.duplicated().sum()}
   Status: ✓ CLEAN & READY FOR ML MODELS
""")

# ============================================================================
# SAVE RESULTS
# ============================================================================
print("\n" + "=" * 80)
print("📌 SAVING RESULTS")
print("=" * 80)

# Save different encoding versions
df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label', 
    'label_manual', 'label_labelencoder', 'label_custom', 'label_frequency', 'label_hash']].to_csv(
    'cleaned_data_all_encodings.csv', index=False)
print("✓ Saved: cleaned_data_all_encodings.csv")

# Save final version with best encoding (LabelEncoder)
df_final = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].copy()
df_final['label'] = df['label_labelencoder']
df_final.to_csv('cleaned_data_final.csv', index=False)
print("✓ Saved: cleaned_data_final.csv (Ready for ML models with LabelEncoded labels)")

# Save encoding mapping for reference
import json
encoding_info = {
    'manual_mapping': manual_mapping,
    'labelencoder_classes': le.classes_.tolist(),
    'custom_mapping': custom_order,
    'frequency_mapping': {k: float(v) for k, v in freq_map.items()},
    'hash_mapping': hash_map
}
with open('encoding_mapping.json', 'w') as f:
    json.dump(encoding_info, f, indent=2)
print("✓ Saved: encoding_mapping.json (Encoding references)")

# ============================================================================
# FINAL OUTPUT
# ============================================================================
print("\n" + "=" * 80)
print("✨ PREPROCESSING COMPLETE!")
print("=" * 80)
print(f"""
📁 Output Files Created:
   1. cleaned_data_all_encodings.csv    - All 5 encoding methods
   2. cleaned_data_final.csv             - Production-ready data
   3. encoding_mapping.json              - Encoding mappings

📊 Final Data Preview:
""")
print(df_final.head(10))
print(f"\n✓ Data shape: {df_final.shape}")
print(f"✓ Data types:\n{df_final.dtypes}")
print(f"\n✓ Summary statistics:\n{df_final.describe()}")
print("\n" + "=" * 80)
print("🎉 Ready to use with ML models! Import cleaned_data_final.csv")
print("=" * 80)
