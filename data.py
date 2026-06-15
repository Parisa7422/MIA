import pandas as pd


def load_projects(filepath: str = "xr_lab_projects_with_status.csv") -> pd.DataFrame:
    """
    Load and return the XR Lab projects dataset.

    :param filepath: Path to the CSV file.
    :return: Cleaned projects dataframe.
    :raises FileNotFoundError: If the CSV file does not exist.
    :raises ValueError: If required columns are missing.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"Projects file not found: {filepath}")

    required_columns = {"title", "description", "collaboration", "status"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_columns}")

    df["collaboration"] = (
        df["collaboration"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    return df
