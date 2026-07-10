import pandas as pd
from pathlib import Path

def test_gene_training_data_has_no_variant_column():
    df = pd.read_csv(Path("data/example_gene_training_data.csv"))
    assert "gene" in df.columns
    assert "variant" not in df.columns
    assert "label_actionable" in df.columns
    assert set(df["label_actionable"].unique()) == {0, 1}
