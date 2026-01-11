import pandas as pd
import numpy as np

# Load header and URL datasets
header_df = pd.read_csv("processed_header_features.csv")  # must contain 'target' column (0 = safe, 1 = malicious)
url_df = pd.read_csv(r"C:\Users\bodav\OneDrive\Desktop\Mini-2\data.csv")        # must contain 'result' column (0 = safe, 1 = malicious)

# Filter header samples
header_safe = header_df[header_df["target"] == 0].sample(n=500, random_state=42).reset_index(drop=True)
header_malicious = header_df[header_df["target"] == 1].sample(n=500, random_state=42).reset_index(drop=True)

# Filter URL samples
url_safe = url_df[url_df["result"] == 0].sample(n=5000, random_state=42).reset_index(drop=True)
url_malicious = url_df[url_df["result"] == 1].sample(n=5000, random_state=42).reset_index(drop=True)

# Repeat headers to match URL count
header_safe_expanded = pd.concat([header_safe] * 10, ignore_index=True)
header_malicious_expanded = pd.concat([header_malicious] * 10, ignore_index=True)

# Shuffle to randomize pairing
header_safe_expanded = header_safe_expanded.sample(frac=1, random_state=42).reset_index(drop=True)
header_malicious_expanded = header_malicious_expanded.sample(frac=1, random_state=42).reset_index(drop=True)

# Fuse safe and malicious sets
fused_safe = pd.concat([header_safe_expanded, url_safe], axis=1)
fused_malicious = pd.concat([header_malicious_expanded, url_malicious], axis=1)

# Combine and label
fused_df = pd.concat([fused_safe, fused_malicious], ignore_index=True)
fused_df["label"] = fused_df["target"]  # final label column

# Save to CSV
fused_df.to_csv("fused_header_url_dataset.csv", index=False)

print("Fusion complete. Dataset saved as 'fused_header_url_dataset.csv'.")
