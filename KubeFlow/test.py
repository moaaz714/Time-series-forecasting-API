import pandas as pd
import os

paths_to_test = [
    "C:\\Users\\moaaz\\Desktop\\desktop folders\\Me\\Polystar internship\\polystar code 1\\MLFlow\\historico3años.xlsx",
    r"C:\Users\moaaz\Desktop\desktop folders\Me\Polystar internship\polystar code 1\MLFlow\historico3años.xlsx",
    "C:/Users/moaaz/Desktop/desktop folders/Me/Polystar internship/polystar code 1/MLFlow/historico3años.xlsx"
]

for path in paths_to_test:
    print(f"\n🔍 Testing path: {path}")
    if os.path.exists(path):
        try:
            df = pd.read_excel(path, engine="openpyxl")
            print(f"✅ SUCCESS: Read Excel file with {len(df)} rows")
        except Exception as e:
            print(f"❌ FAILED: {e}")
    else:
        print("❌ Path does not exist on disk")
