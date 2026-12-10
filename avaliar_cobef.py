"""
avaliar_cobef.py
Avaliação completa dos 3 modelos (encode, mappings, tokenização) para o COBEF 2027:
1. Desempenho em unidades físicas (V, A, mm/min) e conformidade normativa
   (AWS D1.1, ASME IX QW-409.1, ISO 15614-1) nos modelos ONNX já treinados.
2. Avaliação OOV real (materiais inéditos) carregando diretamente os datasets
   pré-gerados em model/tokenização/oov_base/ e model/tokenização/oov_adicao/.

Como rodar na raiz do repositório:
    python avaliar_cobef.py
"""

from pathlib import Path
import json
import re
import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PowerTransformer

from src.data_prep.preprocess_encoder import (
    FEATURES_GASES,
    FEATURES_NUMERICAS,
    FEATURES_ONEHOT_BASE,
    TARGET_COLS,
    criar_vocabulario,
    mapear_materiais,
)
from src.ml_model.model import (
    RedeSoldagemEncode,
    RedeSoldagemMappings,
    RedeSoldagemTokenizacao,
)
from src.ml_model.seed import PARAMS_FIXOS, fixar_seed


BASE_DIR = Path(__file__).resolve().parent


def normalizar_liga(texto: str) -> str:
    """Remove espaços, hífens, barras, pontos e padroniza em minúsculas."""
    return re.sub(r"[\s\-_/\.]+", "", str(texto).strip().lower())


def auditar_oov(df_treino: pd.DataFrame, df_oov: pd.DataFrame, coluna: str) -> None:
    """Confirma 0% de vazamento exato e por variação de grafia entre treino e teste OOV."""
    treino_exato = set(df_treino[coluna].dropna().astype(str).unique())
    oov_exato = set(df_oov[coluna].dropna().astype(str).unique())

    vazamento_exato = treino_exato & oov_exato

    treino_norm = {normalizar_liga(x): x for x in treino_exato}
    oov_norm = {normalizar_liga(x): x for x in oov_exato}

    chaves_vazadas = set(treino_norm.keys()) & set(oov_norm.keys())
    vazamento_grafia = [(treino_norm[k], oov_norm[k]) for k in chaves_vazadas]

    print(f"\n=== Auditoria OOV: {coluna} ===")
    print(f"Ligas únicas no treino: {len(treino_exato)} | no OOV: {len(oov_exato)}")
    print(f"Vazamento exato: {len(vazamento_exato)} -> {vazamento_exato}")
    print(f"Vazamento por grafia diferente: {len(vazamento_grafia)} -> {vazamento_grafia}")
    print(f"Ligas inéditas no OOV: {sorted(oov_exato)}")

    assert len(vazamento_exato) == 0, f"Vazamento exato detectado em {coluna}: {vazamento_exato}"
    assert len(vazamento_grafia) == 0, f"Vazamento por grafia detectado em {coluna}: {vazamento_grafia}"


def metricas_fisicas_e_normativas(y_true_phys: np.ndarray, y_pred_phys: np.ndarray) -> dict:
    """Calcula MAE, RMSE, MAPE, R² físico, contagem de NaN e conformidade normativa."""
    res = {}
    for j, nome in enumerate(["voltagem", "amperagem", "velocidade"]):
        t = y_true_phys[:, j]
        p = y_pred_phys[:, j]
        n_nan = int(np.isnan(p).sum())
        err = p - t
        abs_err = np.abs(err)
        ape = abs_err / np.maximum(np.abs(t), 1e-6) * 100.0
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((t - t.mean()) ** 2))
        res[nome] = {
            "MAE": round(float(np.mean(abs_err)), 2),
            "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "MAPE_%": round(float(np.mean(ape)), 1),
            "P90": round(float(np.percentile(abs_err, 90)), 2),
            "R2_fisico": round(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0, 4),
            "NaN_count": n_nan,
        }

    # Conformidade AWS D1.1 (Voltagem ±7%, Amperagem ±10%, Velocidade ±25%)
    v_ok = np.abs(y_pred_phys[:, 0] - y_true_phys[:, 0]) / np.maximum(y_true_phys[:, 0], 1e-6) <= 0.07
    a_ok = np.abs(y_pred_phys[:, 1] - y_true_phys[:, 1]) / np.maximum(y_true_phys[:, 1], 1e-6) <= 0.10
    s_ok = np.abs(y_pred_phys[:, 2] - y_true_phys[:, 2]) / np.maximum(y_true_phys[:, 2], 1e-6) <= 0.25
    all3_ok = v_ok & a_ok & s_ok

    # Aporte Térmico (Heat Input): razão HI_pred / HI_true independe de constante de unidade
    hi_pred = (y_pred_phys[:, 0] * y_pred_phys[:, 1]) / np.maximum(y_pred_phys[:, 2], 1e-6)
    hi_true = (y_true_phys[:, 0] * y_true_phys[:, 1]) / np.maximum(y_true_phys[:, 2], 1e-6)
    hi_rel_err = (hi_pred / np.maximum(hi_true, 1e-6) - 1.0) * 100.0
    hi_abs_err = np.abs(hi_rel_err)

    res["normativo"] = {
        "AWS_V_7pct_%": round(float(v_ok.mean() * 100.0), 1),
        "AWS_A_10pct_%": round(float(a_ok.mean() * 100.0), 1),
        "AWS_Vel_25pct_%": round(float(s_ok.mean() * 100.0), 1),
        "AWS_Todos3_%": round(float(all3_ok.mean() * 100.0), 1),
        "HI_MAPE_%": round(float(hi_abs_err.mean()), 1),
        "HI_ISO_25pct_%": round(float((hi_abs_err <= 25.0).mean() * 100.0), 1),
        "ASME_HI_excede_0pct_%": round(float((hi_rel_err > 0.0).mean() * 100.0), 1),
    }
    return res


def imprimir_tabela_fisica(titulo: str, resultados: dict) -> None:
    print(f"\n{'=' * 78}")
    print(f"  {titulo}")
    print(f"{'=' * 78}")
    print(f"{'Modelo':<14} | {'V MAE (MAPE)':<16} | {'A MAE (MAPE)':<16} | {'Vel MAE (MAPE)':<18} | {'AWS 3':>6} | {'HI±25%':>6}")
    print("-" * 78)
    for nome, m in resultados.items():
        v = m["voltagem"]
        a = m["amperagem"]
        s = m["velocidade"]
        n = m["normativo"]
        print(
            f"{nome:<14} | "
            f"{v['MAE']:>4.2f}V ({v['MAPE_%']:>4.1f}%)   | "
            f"{a['MAE']:>5.1f}A ({a['MAPE_%']:>4.1f}%)  | "
            f"{s['MAE']:>5.1f} ({s['MAPE_%']:>4.1f}%)      | "
            f"{n['AWS_Todos3_%']:>5.1f}% | "
            f"{n['HI_ISO_25pct_%']:>5.1f}%"
        )
    print("-" * 78)
    for nome, m in resultados.items():
        n = m["normativo"]
        nans = {k: m[k]["NaN_count"] for k in ("voltagem", "amperagem", "velocidade") if m[k]["NaN_count"] > 0}
        aviso_nan = f" | ⚠️ NaN inversa YJ: {nans}" if nans else ""
        print(
            f"  {nome:<12} -> AWS V(±7%): {n['AWS_V_7pct_%']:>4.1f}% | "
            f"A(±10%): {n['AWS_A_10pct_%']:>4.1f}% | Vel(±25%): {n['AWS_Vel_25pct_%']:>4.1f}% | "
            f"HI MAPE: {n['HI_MAPE_%']:>4.1f}% | ASME HI>0%: {n['ASME_HI_excede_0pct_%']:>4.1f}%{aviso_nan}"
        )


def avaliar_onnx_holdout() -> dict:
    """Parte 1: Avalia os 3 modelos ONNX já salvos no holdout X_test em unidades físicas e normativas."""
    modelos = [
        ("encode", BASE_DIR / "model" / "encode" / "modelo_encode.onnx", BASE_DIR / "model" / "encode" / "dados_encode.pt", BASE_DIR / "model" / "encode" / "yscaler_v1.joblib"),
        ("mappings", BASE_DIR / "model" / "mappings" / "modelo_mappings.onnx", BASE_DIR / "model" / "mappings" / "dados_mapping.pt", BASE_DIR / "model" / "mappings" / "yscaler_v1.joblib"),
        ("tokenizacao", BASE_DIR / "model" / "tokenização" / "modelo_tokenizacao.onnx", BASE_DIR / "model" / "tokenização" / "dados_token.pt", BASE_DIR / "model" / "tokenização" / "yscaler_v1.joblib"),
    ]
    saida = {}
    n_holdout = 0
    for nome, onnx_p, pt_p, ys_p in modelos:
        dados = torch.load(pt_p, weights_only=True)
        y_scaler = joblib.load(ys_p)
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])

        if nome == "encode":
            pred_s = sess.run(None, {"x_num": dados["X_test_num"].numpy()})[0]
        else:
            pred_s = sess.run(
                None,
                {
                    "x_num": dados["X_test_num"].numpy(),
                    "x_material_base": dados["X_test_emb_base"].numpy(),
                    "x_material_add": dados["X_test_emb_add"].numpy(),
                },
            )[0]

        y_true_phys = y_scaler.inverse_transform(dados["y_test"].numpy())
        y_pred_phys = y_scaler.inverse_transform(pred_s)
        n_holdout = len(y_true_phys)
        saida[nome] = metricas_fisicas_e_normativas(y_true_phys, y_pred_phys)

    imprimir_tabela_fisica(
        f"PARTE 1: HOLDOUT ATUAL (ONNX, n={n_holdout}) — UNIDADES FÍSICAS E NORMAS",
        saida,
    )
    return saida


def _treinar_um_modelo_oov(modelo, X_tr_tuple, y_tr, X_te_tuple, dev, epochs=200, patience=20) -> np.ndarray:
    """Treina um modelo com early stopping em validação interna (15% do treino) e prediz no OOV."""
    n = len(y_tr)
    idx = np.random.RandomState(42).permutation(n)
    n_val = max(16, int(0.15 * n))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    modelo = modelo.to(dev)
    opt = optim.AdamW(
        modelo.parameters(),
        lr=PARAMS_FIXOS["learning_rate"],
        weight_decay=PARAMS_FIXOS["weight_decay"],
    )
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    pesos = torch.tensor(PARAMS_FIXOS.get("loss_weights", (0.1, 0.1, 0.8)), device=dev)
    crit = nn.MSELoss(reduction="none")

    best_loss = float("inf")
    best_state = None
    sem_melhora = 0
    bs = PARAMS_FIXOS["batch_size"]

    for _ in range(epochs):
        modelo.train()
        perm = tr_idx[np.random.permutation(len(tr_idx))]
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i : i + bs]
            inps = [t[b].to(dev) for t in X_tr_tuple]
            yb = y_tr[b].to(dev)
            opt.zero_grad()
            pred = modelo(*inps)
            loss = (crit(pred, yb).mean(dim=0) * pesos).sum()
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()

        modelo.eval()
        with torch.no_grad():
            inps_v = [t[val_idx].to(dev) for t in X_tr_tuple]
            pv = modelo(*inps_v)
            val_mse = float(nn.functional.mse_loss(pv, y_tr[val_idx].to(dev)).item())

        sched.step(val_mse)
        if val_mse < best_loss:
            best_loss = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= patience:
                break

    modelo.load_state_dict(best_state)
    modelo.eval()
    with torch.no_grad():
        pred_te = modelo(*[t.to(dev) for t in X_te_tuple]).cpu().numpy()
    return pred_te


def _empacotar_oov(y_te_s, p_s, y_te_phys, y_scaler) -> dict:
    mse = float(np.mean((p_s - y_te_s) ** 2))
    mae = float(np.mean(np.abs(p_s - y_te_s)))
    ss_res = np.sum((y_te_s - p_s) ** 2, axis=0)
    ss_tot = np.sum((y_te_s - y_te_s.mean(axis=0)) ** 2, axis=0)
    r2 = float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-8)))

    p_phys = y_scaler.inverse_transform(p_s)
    out = metricas_fisicas_e_normativas(y_te_phys, p_phys)
    out["scaled"] = {"MSE": round(mse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)}
    return out


def avaliar_oov_salvo(df: pd.DataFrame, nome_cenario: str, seed: int = 42) -> dict:
    """
    Parte 2: Avalia os 3 modelos usando exatamente os arquivos gerados em
    model/tokenização/<nome_cenario>/ (dados_oov_*.pt, token_v1.joblib e yscaler_v1.joblib).
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dir_oov = BASE_DIR / "model" / "tokenização" / nome_cenario

    dados_oov = torch.load(dir_oov / f"dados_{nome_cenario}.pt", weights_only=True)
    y_scaler = joblib.load(dir_oov / "yscaler_v1.joblib")
    meta = joblib.load(dir_oov / "token_v1.joblib")

    col_grupo = meta["coluna_omitida"]
    ligas_oov_norm = {normalizar_liga(l) for l in meta["ligas_oov"]}

    # Reconstrói exatamente o mesmo split do .pt a partir de ligas_oov para encode e mappings
    mask_test = df[col_grupo].apply(
        lambda x: False if pd.isna(x) else normalizar_liga(str(x)) in ligas_oov_norm
    )
    df_tr = df[~mask_test].copy()
    df_te = df[mask_test].copy()

    # Confirma alinhamento 1:1 entre o CSV e o arquivo .pt carregado
    assert len(df_tr) == len(dados_oov["y_train"]), (
        f"Treino desalinhado em {nome_cenario}: CSV={len(df_tr)} vs .pt={len(dados_oov['y_train'])}"
    )
    assert len(df_te) == len(dados_oov["y_test"]), (
        f"Teste desalinhado em {nome_cenario}: CSV={len(df_te)} vs .pt={len(dados_oov['y_test'])}"
    )

    auditar_oov(df_tr, df_te, col_grupo)

    X_tr = df_tr.drop(columns=TARGET_COLS)
    X_te = df_te.drop(columns=TARGET_COLS)
    y_tr_s = dados_oov["y_train"]
    y_te_s = dados_oov["y_test"].numpy()
    y_te_phys = df_te[TARGET_COLS].to_numpy(dtype=np.float64)

    # Tensores tabulares já pré-processados carregados direto do .pt
    Xtr_tab = dados_oov["X_train_num"]
    Xte_tab = dados_oov["X_test_num"]

    # Preprocessor One-Hot completo (encode) ajustado exclusivamente no treino deste split OOV
    gases = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("sc", MinMaxScaler())])
    prep_enc = ColumnTransformer(
        [
            ("num", PowerTransformer(method="yeo-johnson"), FEATURES_NUMERICAS),
            ("gases", gases, FEATURES_GASES),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(FEATURES_ONEHOT_BASE) + ["material_base", "material_adicao"],
            ),
        ],
        remainder="drop",
    )
    Xtr_enc = torch.tensor(np.ascontiguousarray(prep_enc.fit_transform(X_tr), dtype=np.float32))
    Xte_enc = torch.tensor(np.ascontiguousarray(prep_enc.transform(X_te), dtype=np.float32))

    comum = dict(
        hidden_size=PARAMS_FIXOS["hidden_size"],
        num_layers=PARAMS_FIXOS["num_layers"],
        dropout_rate=PARAMS_FIXOS["dropout_rate"],
        activation=PARAMS_FIXOS["activation"],
    )

    resultados = {}

    # 1) Encode (One-Hot -> ligas OOV viram vetor zero)
    fixar_seed(seed)
    m_enc = RedeSoldagemEncode(num_features_continuas=Xtr_enc.shape[1], **comum)
    p_enc_s = _treinar_um_modelo_oov(m_enc, (Xtr_enc,), y_tr_s, (Xte_enc,), dev)
    resultados["encode"] = _empacotar_oov(y_te_s, p_enc_s, y_te_phys, y_scaler)

    # 2) Mappings (Entity Embeddings -> ligas OOV viram UNK=0)
    vb = criar_vocabulario(X_tr["material_base"])
    va = criar_vocabulario(X_tr["material_adicao"])
    fixar_seed(seed)
    m_map = RedeSoldagemMappings(
        num_features_continuas=Xtr_tab.shape[1],
        num_classes_base=len(vb) + 1,
        num_classes_add=len(va) + 1,
        emb_dim=PARAMS_FIXOS["emb_dim"],
        **comum,
    )
    p_map_s = _treinar_um_modelo_oov(
        m_map,
        (
            Xtr_tab,
            torch.tensor(mapear_materiais(X_tr["material_base"], vb), dtype=torch.long),
            torch.tensor(mapear_materiais(X_tr["material_adicao"], va), dtype=torch.long),
        ),
        y_tr_s,
        (
            Xte_tab,
            torch.tensor(mapear_materiais(X_te["material_base"], vb), dtype=torch.long),
            torch.tensor(mapear_materiais(X_te["material_adicao"], va), dtype=torch.long),
        ),
        dev,
    )
    resultados["mappings"] = _empacotar_oov(y_te_s, p_map_s, y_te_phys, y_scaler)

    # 3) Tokenização (usa diretamente os tensores salvos em dados_oov_*.pt)
    fixar_seed(seed)
    m_tok = RedeSoldagemTokenizacao(
        num_features_continuas=Xtr_tab.shape[1],
        num_buckets=meta["ngram"]["num_buckets"],
        emb_dim=PARAMS_FIXOS["emb_dim"],
        **comum,
    )
    p_tok_s = _treinar_um_modelo_oov(
        m_tok,
        (
            Xtr_tab,
            dados_oov["X_train_emb_base"],
            dados_oov["X_train_emb_add"],
        ),
        y_tr_s,
        (
            Xte_tab,
            dados_oov["X_test_emb_base"],
            dados_oov["X_test_emb_add"],
        ),
        dev,
    )
    resultados["tokenizacao"] = _empacotar_oov(y_te_s, p_tok_s, y_te_phys, y_scaler)

    n_ligas_oov = len(meta["ligas_oov"])
    titulo = f"PARTE 2: OOV 100% INÉDITO ({nome_cenario.upper()} — {n_ligas_oov} ligas, n={len(X_te)} amostras)"
    imprimir_tabela_fisica(titulo, resultados)
    for nome, m in resultados.items():
        print(f"  [Escala Yeo-Johnson] {nome:<12}: MSE={m['scaled']['MSE']:.4f} | MAE={m['scaled']['MAE']:.4f} | R²={m['scaled']['R2']:.4f}")
    return resultados


if __name__ == "__main__":
    res_holdout = avaliar_onnx_holdout()

    csv_path = BASE_DIR / "data" / "processed" / "dados_preprocessados.csv"
    df = pd.read_csv(csv_path)

    res_oov_base = avaliar_oov_salvo(df, "oov_base", seed=42)
    res_oov_add = avaliar_oov_salvo(df, "oov_adicao", seed=42)

    out_json = BASE_DIR / "resultados_cobef.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "holdout_atual_onnx": res_holdout,
                "oov_material_base": res_oov_base,
                "oov_material_adicao": res_oov_add,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nResultados completos salvos em: {out_json}")