from pathlib import Path
import random
import numpy as np
import torch

from src.ml_model.train import treinar_cv


def fixar_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Hiperparâmetros 100% fixos e idênticos (ceteris paribus) para os 3 modelos
PARAMS_FIXOS = {
    "emb_dim": 16,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout_rate": 0.1,
    "activation": "silu",
    "optimizer": "AdamW",
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "loss_weights": (0.05, 0.15, 0.8),
}


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]

    experimentos = [
        {
            "modo": "encode",
            "data_path": str(base_dir / "model" / "encode" / "dados_encode.pt"),
            "onnx_path": str(base_dir / "model" / "encode" / "modelo_encode.onnx"),
        },
        {
            "modo": "mappings",
            "data_path": str(base_dir / "model" / "mappings" / "dados_mapping.pt"),
            "onnx_path": str(base_dir / "model" / "mappings" / "modelo_mappings.onnx"),
            "mappings_path": str(base_dir / "model" / "mappings" / "mappings_v1.joblib"),
        },
        {
            "modo": "tokenizacao",
            "data_path": str(base_dir / "model" / "tokenização" / "dados_token.pt"),
            "onnx_path": str(base_dir / "model" / "tokenização" / "modelo_tokenizacao.onnx"),
            "token_path": str(base_dir / "model" / "tokenização" / "token_v1.joblib"),
        },
    ]

    for exp in experimentos:
        fixar_seed(42)
        treinar_cv(
            modo=exp["modo"],
            params=PARAMS_FIXOS,
            data_path=exp["data_path"],
            onnx_path=exp["onnx_path"],
            mappings_path=exp.get("mappings_path"),
            token_path=exp.get("token_path"),
            epochs=200,
            patience=20,
            k_folds=5,
            seed=42,
        )