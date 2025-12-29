import os
import pandas as pd
import joblib
from types import SimpleNamespace

# Import from the package (scripts)
from scripts.train import train

def test_train_smoke(tmp_path, monkeypatch):
    # Create tiny train and test CSVs
    train_df = pd.DataFrame({
        "text": ["good movie", "bad movie", "great film", "terrible film"],
        "label": [1, 0, 1, 0]
    })
    test_df = pd.DataFrame({
        "text": ["good film", "bad film"],
        "label": [1, 0]
    })

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    models_dir.mkdir()

    train_csv = data_dir / "dreaddit-train.csv"
    test_csv = data_dir / "dreaddit-test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    # Monkeypatch MLflow start_run to a no-op context manager to avoid external env dependency
    class DummyRun:
        def __enter__(self): return SimpleNamespace(info=SimpleNamespace(run_id="dummy"))
        def __exit__(self, exc_type, exc, tb): return False

    monkeypatch.setattr("mlflow.start_run", lambda *args, **kwargs: DummyRun())

    # Call train with explicit paths
    acc = train(
        train_path=str(train_csv),
        test_path=str(test_csv),
        model_path=str(models_dir / "model.pkl"),
        vectorizer_path=str(models_dir / "vectorizer.pkl"),
        mlflow_uri=None,
        experiment_name="test-experiment"
    )

    # Basic assertions
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0
    assert (models_dir / "model.pkl").exists()
    assert (models_dir / "vectorizer.pkl").exists()
