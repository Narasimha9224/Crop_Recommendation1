#!/usr/bin/env python3
"""
🎯 MENTOR DEMO: Quick Preprocessing Showcase
Run this to demonstrate key results in 30 seconds
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

print("🚀 MENTOR DEMO: Data Preprocessing Results")
print("=" * 50)

# Load and show original data
df = pd.read_csv('dataset/Crop_Recommendation_12_Crops_Small_600Rows.csv')
print(f"📊 Original Dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Missing values: {df.isnull().sum().sum()}")
print(f"   Duplicates: {df.duplicated().sum()}")

# Quick preprocessing demo
print("\n⚡ APPLYING PREPROCESSING...")

# 1. Missing values
df['rainfall'] = df['rainfall'].fillna(df['rainfall'].mean())
df['temperature'] = df['temperature'].fillna(df['temperature'].median())
df['label'] = df['label'].fillna(df['label'].mode()[0])

# 2. Duplicates
df = df.drop_duplicates()

# 3. Encoding
le = LabelEncoder()
df['label_encoded'] = le.fit_transform(df['label'])

print("✅ PREPROCESSING COMPLETE!")
print(f"   Final shape: {df.shape}")
print(f"   Missing values: {df.isnull().sum().sum()}")
print(f"   Duplicates: {df.duplicated().sum()}")

print("\n📋 SAMPLE RESULTS:")
print(df[['label', 'label_encoded']].head(8))

print("\n🎯 KEY ACHIEVEMENTS:")
print("   ✅ Missing Values: All filled (Mean/Median/Mode)")
print("   ✅ Duplicates: Removed")
print("   ✅ Labels: Encoded for ML")
print("   ✅ Ready for training models!")

print("\n" + "=" * 50)
print("✨ Demo complete! Questions?")