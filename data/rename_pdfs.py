import os
import pandas as pd

# Path to the CSV file
csv_file = "filenames.csv"

# Folder containing the PDFs
pdf_folder = "data\pdfs"   # change if needed

# Load the mapping
df = pd.read_csv(csv_file)

for _, row in df.iterrows():
    old_file = os.path.join(pdf_folder, row["old_name"])
    new_file = os.path.join(pdf_folder, row["new_name"])

    if os.path.exists(old_file):
        os.rename(old_file, new_file)
        print(f"Renamed: {row['old_name']} -> {row['new_name']}")
    else:
        print(f"Missing file: {row['old_name']}")