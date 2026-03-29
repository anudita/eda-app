import pandas as pd


def load_multiple_csvs(uploaded_files):
    """
    Load uploaded CSV files into a dictionary

    Args:
        uploaded_files: list of Streamlit UploadedFile objects

    Returns:
        dict of {"filename": DataFrame}
    """
    datasets = {}

    for file in uploaded_files:
        name = file.name.replace(".csv", "")
        df = pd.read_csv(file)
        datasets[name] = df

    return datasets