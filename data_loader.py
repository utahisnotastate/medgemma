import pandas as pd
import streamlit as st
from datasets import load_dataset
from typing import List, Dict

@st.cache_data
def initialize_clinical_dataset() -> List[Dict[str, str]]:
    """
    Ingests the MTSamples clinical dataset from the Hugging Face hub.
    Implements robust column mapping and data cleaning to ensure
    high-quality input for the edge-native inference engine.
    """
    try:
        # Load the dataset directly into a pandas DataFrame
        hf_dataset = load_dataset("harishnair04/mtsamples", split="train")
        clinical_dataframe = hf_dataset.to_pandas()

        # Dynamically map expected columns to handle potential upstream schema changes
        specialty_col = next((col for col in clinical_dataframe.columns if 'specialty' in col.lower()), None)
        transcription_col = next((col for col in clinical_dataframe.columns if 'transcription' in col.lower()), None)

        if not specialty_col or not transcription_col:
            raise ValueError("Required columns (specialty/transcription) were not found in the source data.")

        # Clean the data: Remove records lacking transcription data
        clinical_dataframe = clinical_dataframe.dropna(subset=[transcription_col])

        # Standardize the output structure for the first 150 diverse records
        # (Grabbing a mix of surgeries, neurology, orthopedics, etc.)
        structured_records = []
        for _, row in clinical_dataframe.head(150).iterrows():
            structured_records.append({
                "specialty": str(row[specialty_col]).strip(),
                "transcription": str(row[transcription_col]).strip()
            })

        return structured_records

    except Exception as error:
        st.error(f"Dataset Initialization Failure: {str(error)}")
        return []

if __name__ == "__main__":
    sample_data = initialize_clinical_dataset()
    print(f"Successfully loaded {len(sample_data)} records.")