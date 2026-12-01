"""
This script converts any inputed csv into a excel
"""
#######IMPORT
from pathlib import Path
import pandas as pd
#######

ROOT = Path(__file__).resolve().parents[2]  # repository root, derived from this file's location


def convert_csv_to_excel(csv_path, excel_path):
  try:
    # Read the CSV file into a pandas DataFrame
    df = pd.read_csv(csv_path)

    # Export the DataFrame to an Excel file (index=False avoids writing row numbers)
    df.to_excel(excel_path, index=False)

    print(f"Success! Converted '{csv_path}' to '{excel_path}'.")

  except Exception as e:
    print(f"An error occurred: {e}")


# Example usage
if __name__ == "__main__":
  input_csv = str(ROOT / "data/raw_data/BOM_Chains_V3.csv")  # Replace with your CSV file path
  output_excel = str(ROOT / "data/raw_data/BOM_Chains_V3.xlsx")  # Replace with your desired Excel file path

  convert_csv_to_excel(input_csv, output_excel)