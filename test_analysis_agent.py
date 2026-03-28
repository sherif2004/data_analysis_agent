import os
import sys
from pathlib import Path

# Add project root to sys path
sys.path.insert(0, str(Path(r"d:/learning/NTI Projects/coding/Graduation project/under testing/V2")))

import pandas as pd
from analysis_agent import run_analysis_agent, TOOLS

def main():
    print("TOOLS length:", len(TOOLS))
    
    # Create mock dataset
    df = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=100, freq="D"),
        "sales": pd.Series(range(100)) + 50,
        "category": ["A", "B", "C", "D"] * 25
    })
    
    schema = {
        "columns": ["date", "sales", "category"],
        "numeric_columns": ["sales"],
        "categorical_columns": ["category"],
        "datetime_columns": ["date"]
    }
    
    groq_api_key = os.getenv("OPENROUTER_API_KEY") 
    # Use OPENROUTER_API_KEY if testing, but wait, the prompt asks for Groq...
    # Let's just create a dummy if the key isn't present to see if it gracefully errors.
    print(f"API Key present: {bool(groq_api_key)}")
    
    res = run_analysis_agent(
        question="Plot the daily sales over time",
        cleaned_df=df,
        schema=schema,
        groq_api_key=groq_api_key,
    )
    
    print("\nResult keys:", res.keys())
    print("Success:", res["success"])
    
    if res["success"]:
        print("\nPlan tools:", [t["name"] for t in res["plan"]["tools"]])
        r = res["result"]
        print("\nTitle:", r.get("title"))
        print("\nExplanation:", r.get("explanation"))
        print("\nExpansion:")
        for k, v in r.get("expansion", {}).items():
            print(f"  {k}: {v}")
    else:
        print("\nError:", res["error"])

if __name__ == "__main__":
    main()
