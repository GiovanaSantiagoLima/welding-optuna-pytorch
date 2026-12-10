import copy
import io
import os
import joblib
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.optim as optim

from .dataset import data_loader_cross_validation
from .model import (
    RedeSoldagemEncode,
    RedeSoldagemMappings,
    RedeSoldagemTokenizacao,
)

OUTPUT_NAMES = ["voltagem", "amperagem", "velocidade"]


def calcular_metricas(
    preds: torch.Tensor,
    targets: torch.Tensor,
    pesos: list[float] | tuple[float, ...] | None = None,
) -> dict:
    if pesos is None:
        pesos = [1.0] * len(OUTPUT_NAMES)

    pesos_arr = np.array(pesos, dtype=float)
    pesos_norm = pesos_arr / pesos_arr.sum()

    result = {}
    for i, nome in enumerate(OUTPUT_NAMES):
        p = preds[:, i]
        t = targets[:, i]
        mse = float(nn.functional.mse_loss(p, t).item())
        mae = float(nn.functional.l1_loss(p, t).item())
        ss_res = float(((t - p) ** 2).sum().item())
        ss_tot = float(((t - t.mean()) ** 2).sum().item())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        result[f"mse_{nome}"] = mse
        result[f"mae_{nome}"] = mae
        result[f"r2_{nome}"] = r2

    result["mse"] = float(np.mean([result[f"mse_{n}"] for n in OUTPUT_NAMES]))
    result["mae"] = float(np.mean([result[f"mae_{n}"] for n in OUTPUT_NAMES]))
    result["r2"] = float(np.mean([result[f"r2_{n}"] for n in OUTPUT_NAMES]))

    result["mse_ponderado"] = float(
        np.average([result[f"mse_{n}"] for n in OUTPUT_NAMES], weights=pesos_norm)
    )
    result["mae_ponderado"] = float(
        np.average([result[f"mae_{n}"] for n in OUTPUT_NAMES], weights=pesos_norm)
    )
    result["r2_ponderado"] = float(
        np.average([result[f"r2_{n}"] for n in OUTPUT_NAMES], weights=pesos_norm)
    )
    return result


def imprimir_metricas(medias: dict, stds: dict | None = None) -> None:
    sep = "-" * 64
    print(f"\n{sep}")
    print(f"{'':>16}  {'MSE':>14}  {'MAE':>14}  {'R2':>14}")
    print(sep)
    linhas = [
        ("voltagem", "mse_voltagem", "mae_voltagem", "r2_voltagem"),
        ("amperagem", "mse_amperagem", "mae_amperagem", "r2_amperagem"),
        ("velocidade", "mse_velocidade", "mae_velocidade", "r2_velocidade"),
        ("geral", "mse", "mae", "r2"),
        ("ponderado", "mse_ponderado", "mae_ponderado", "r2_ponderado"),
    ]
    for nome, k_mse, k_mae, k_r2 in linhas:
        if stds:
            print(
                f"  {nome.upper():<14}"
                f"  {medias[k_mse]:.4f}+-{stds[k_mse]:.4f}"
                f"  {medias[k_mae]:.4f}+-{stds[k_mae]:.4f}"
                f"  {medias[k_r2]:.4f}+-{stds[k_r2]:.4f}"
            )
        else:
            print(
                f"  {nome.upper():<14}"
                f"  {medias[k_mse]:>14.4f}"
                f"  {medias[k_mae]:>14.4f}"
                f"  {medias[k_r2]:>14.4f}"
            )
    print(f"{sep}\n")


def _instanciar_modelo(
    modo: str,
    num_features: int,
    params: dict,
    mappings_path: str | None = None,
    token_path: str | None = None,
) -> nn.Module:
    comum = dict(
        num_features_continuas=num_features,
        hidden_size=params["hidden_size"],
        num_layers=params["num_layers"],
        dropout_rate=params["dropout_rate"],
        activation=params["activation"],
    )
    if modo == "encode":
        return RedeSoldagemEncode(**comum)
    if modo == "mappings":
        m = joblib.load(mappings_path)
        return RedeSoldagemMappings(
            **comum,
            num_classes_base=m["num_classes_base"],
            num_classes_add=m["num_classes_add"],
            emb_dim=params["emb_dim"],
        )
    if modo == "tokenizacao":
        tok = joblib.load(token_path)
        num_buckets = tok["ngram"]["num_buckets"]
        return RedeSoldagemTokenizacao(
            **comum,
            num_buckets=num_buckets,
            emb_dim=params["emb_dim"],
        )
    raise ValueError(f"Modo inválido: {modo}")


def treinar_cv(
    modo: str,
    params: dict,
    data_path: str,
    onnx_path: str,
    mappings_path: str | None = None,
    token_path: str | None = None,
    epochs: int = 200,
    patience: int = 20,
    k_folds: int = 5,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"\n================ [{modo.upper()}] Dispositivo: {dev} ================")

    dataloaders_folds = data_loader_cross_validation(
        data_path, modo=modo, batch_size=params["batch_size"], k_folds=k_folds, seed=seed
    )
    batch_exemplo, _ = next(iter(dataloaders_folds[0][0]))
    num_features = batch_exemplo[0].shape[1]

    pesos_loss = torch.tensor(params.get("loss_weights", [0.1, 0.1, 0.8]), device=dev)
    criterion_base = nn.MSELoss(reduction="none")

    metricas_folds = []
    melhor_mse_global = float("inf")
    melhor_estado = None
    melhor_dummy = None

    for fold, (loader_treino, loader_val) in enumerate(dataloaders_folds):
        torch.manual_seed(seed + fold)
        np.random.seed(seed + fold)

        modelo = _instanciar_modelo(
            modo, num_features, params, mappings_path=mappings_path, token_path=token_path
        ).to(dev)

        optimizer = optim.AdamW(
            modelo.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(5, patience // 4)
        )

        best_val_mse = float("inf")
        best_metricas_fold = None
        sem_melhora = 0

        for epoca in range(1, epochs + 1):
            modelo.train()
            for inputs, y_batch in loader_treino:
                inputs = [t.to(dev) for t in inputs]
                y_batch = y_batch.to(dev)

                optimizer.zero_grad()
                pred = modelo(*inputs)
                loss = (criterion_base(pred, y_batch).mean(dim=0) * pesos_loss).sum()
                loss.backward()
                nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
                optimizer.step()

            modelo.eval()
            preds_val, targets_val = [], []
            with torch.no_grad():
                for inputs_v, y_v in loader_val:
                    inputs_v = [t.to(dev) for t in inputs_v]
                    preds_val.append(modelo(*inputs_v).cpu())
                    targets_val.append(y_v)

            metricas = calcular_metricas(torch.cat(preds_val), torch.cat(targets_val), pesos=pesos_loss.cpu().tolist())
            scheduler.step(metricas["mse"])

            if metricas["mse"] < best_val_mse:
                best_val_mse = metricas["mse"]
                best_metricas_fold = metricas
                sem_melhora = 0
                if best_val_mse < melhor_mse_global:
                    melhor_mse_global = best_val_mse
                    melhor_estado = copy.deepcopy(modelo.state_dict())
                    melhor_dummy = tuple(t[:1].to(dev) for t in inputs_v)
            else:
                sem_melhora += 1
                if sem_melhora >= patience:
                    break

        metricas_folds.append(best_metricas_fold)
        print(f"  Fold {fold+1}/{k_folds} -> MSE: {best_metricas_fold['mse']:.4f} | R2: {best_metricas_fold['r2']:.4f}")

    medias = {k: float(np.mean([m[k] for m in metricas_folds])) for k in metricas_folds[0]}
    stds = {k: float(np.std([m[k] for m in metricas_folds])) for k in metricas_folds[0]}
    print(f"\n  METRICAS 5-FOLD CV ({modo.upper()}) - media +- desvio padrao")
    imprimir_metricas(medias, stds)

    modelo.load_state_dict(melhor_estado)
    modelo.eval()

    if modo == "encode":
        input_names = ["x_num"]
        dynamic_axes = {"x_num": {0: "batch_size"}, "outputs": {0: "batch_size"}}
    else:
        input_names = ["x_num", "x_material_base", "x_material_add"]
        dynamic_axes = {
            "x_num": {0: "batch_size"},
            "x_material_base": {0: "batch_size"},
            "x_material_add": {0: "batch_size"},
            "outputs": {0: "batch_size"},
        }

    buf = io.BytesIO()
    torch.onnx.export(
        modelo,
        melhor_dummy,
        buf,
        export_params=True,
        input_names=input_names,
        output_names=["outputs"],
        dynamo=False,
        dynamic_axes=dynamic_axes,
    )
    buf.seek(0)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    onnx.save_model(onnx.load_model_from_string(buf.getvalue()), onnx_path, save_as_external_data=False)
    print(f"  ONNX salvo sem leakage em: {onnx_path}")

    dados = torch.load(data_path, weights_only=True)
    with torch.no_grad():
        if modo == "encode":
            p_test = modelo(dados["X_test_num"].to(dev)).cpu()
        else:
            p_test = modelo(
                dados["X_test_num"].to(dev),
                dados["X_test_emb_base"].to(dev),
                dados["X_test_emb_add"].to(dev),
            ).cpu()
    met_test = calcular_metricas(p_test, dados["y_test"])
    print(f"  Holdout X_test ({modo.upper()}): MSE={met_test['mse']:.4f} | MAE={met_test['mae']:.4f} | R2={met_test['r2']:.4f}")
    return {"cv_mean": medias, "cv_std": stds, "holdout": met_test}