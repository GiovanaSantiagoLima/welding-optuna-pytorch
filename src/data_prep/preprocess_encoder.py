from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PowerTransformer

from src.data_prep.material import MAX_NGRAMS, NGRAM_SIZES, NUM_BUCKETS, encode as encode_ngram


TARGET_COLS = ["voltagem", "amperagem", "velocidade_de_soldagem"]

FEATURES_NUMERICAS = [
    "espessura", "diametro_base", "angulo", "nariz", "abertura_raiz",
    "pre_aquecimento", "temperatura_interpasse", "diametro_arame",
    "vazao_gas_tocha", "vazao_gas_purga",
]
FEATURES_GASES = [
    "tocha_AR", "tocha_CO2", "tocha_O2", "tocha_N2", "tocha_SemGas",
    "purga_AR", "purga_CO2", "purga_O2", "purga_N2", "purga_SemGas",
]
FEATURES_ONEHOT_BASE = [
    "tipo_peca", "passe", "goivagem", "cobre_junta", "polaridade",
    "progressao", "processo", "normas_referencia", "tipo_chanfro",
    "posicao_peca", "limpeza", "pnumber",
]


def _normalizar_liga(texto: str) -> str:
    """Padroniza o nome da liga removendo espaços, hífens, barras, pontos e caixa alta."""
    return re.sub(r"[\s\-_/\.]+", "", str(texto).strip().lower())


def criar_vocabulario(series: pd.Series) -> dict:
    """Cria mapeamento {categoria: id} começando em 1, reservando 0 para UNK/nulo."""
    categorias = sorted(series.dropna().astype(str).unique())
    return {mat: idx + 1 for idx, mat in enumerate(categorias)}


def mapear_materiais(series: pd.Series, vocab: dict) -> np.ndarray:
    """Converte série textual em array 1D de inteiros (OOV e NaN -> 0)."""
    return np.array(
        [0 if pd.isna(m) else vocab.get(str(m), 0) for m in series],
        dtype=np.int64,
    )


def tokenizar_materiais(series: pd.Series) -> np.ndarray:
    """Converte série textual em matriz 2D (N, MAX_NGRAMS) de buckets n-grama."""
    cache = {m: encode_ngram(str(m)) for m in series.dropna().unique()}
    vazio = encode_ngram("")
    return np.array([vazio if pd.isna(m) else cache[m] for m in series], dtype=np.int64)


def _criar_preprocessor(incluir_materiais_ohe: bool) -> ColumnTransformer:
    gases_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", MinMaxScaler()),
    ])

    onehot_cols = list(FEATURES_ONEHOT_BASE)
    if incluir_materiais_ohe:
        onehot_cols += ["material_base", "material_adicao"]

    return ColumnTransformer(
        transformers=[
            ("num", PowerTransformer(method="yeo-johnson"), FEATURES_NUMERICAS),
            ("gases", gases_pipeline, FEATURES_GASES),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot_cols),
        ],
        remainder="drop",
    )


def gerar_todos_os_datasets(
    df: pd.DataFrame,
    base_dir: Path,
    test_size: float = 0.1,
    seed: int = 42,
) -> None:
    """
    Gera em uma única execução sincronizada os artefatos in-distribution de:
      - model/encode/       (One-Hot completo)
      - model/mappings/     (78 cols tabulares + IDs separados base/adição)
      - model/tokenização/  (78 cols tabulares idênticas + n-gramas (2,3), 512 buckets)

    Garante split idêntico, mesmo y_scaler (PowerTransformer) e zero leakage.
    """
    df = df.copy()
    X = df.drop(columns=TARGET_COLS)
    y = df[TARGET_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    # Mesmo y_scaler ajustado EXCLUSIVAMENTE no treino
    y_scaler = PowerTransformer(method="yeo-johnson")
    y_train_scaled = np.ascontiguousarray(y_scaler.fit_transform(y_train), dtype=np.float32)
    y_test_scaled = np.ascontiguousarray(y_scaler.transform(y_test), dtype=np.float32)

    # 1) Preprocessor tabular compartilhado (78 colunas exatas, mantendo pnumber=7 e pnumber=8)
    prep_tab = _criar_preprocessor(incluir_materiais_ohe=False)
    X_train_tab = np.ascontiguousarray(prep_tab.fit_transform(X_train), dtype=np.float32)
    X_test_tab = np.ascontiguousarray(prep_tab.transform(X_test), dtype=np.float32)
    assert X_train_tab.shape[1] == 78, (
        f"Esperado 78 colunas tabulares (incluindo pnumber=7 e 8), obtido {X_train_tab.shape[1]}"
    )

    # 2) Preprocessor One-Hot completo (encode)
    prep_enc = _criar_preprocessor(incluir_materiais_ohe=True)
    X_train_enc = np.ascontiguousarray(prep_enc.fit_transform(X_train), dtype=np.float32)
    X_test_enc = np.ascontiguousarray(prep_enc.transform(X_test), dtype=np.float32)

    # --- Salvar ENCODE ---
    dir_enc = base_dir / "model" / "encode"
    dir_enc.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "X_train_num": torch.tensor(X_train_enc, dtype=torch.float32),
            "X_test_num": torch.tensor(X_test_enc, dtype=torch.float32),
            "y_train": torch.tensor(y_train_scaled, dtype=torch.float32),
            "y_test": torch.tensor(y_test_scaled, dtype=torch.float32),
        },
        dir_enc / "dados_encode.pt",
    )
    joblib.dump(prep_enc, dir_enc / "preprocessor_v1.joblib")
    joblib.dump(y_scaler, dir_enc / "yscaler_v1.joblib")

    # --- Salvar MAPPINGS (vocabulários independentes, UNK=0) ---
    vocab_base = criar_vocabulario(X_train["material_base"])
    vocab_add = criar_vocabulario(X_train["material_adicao"])
    mappings = {
        "material_base": vocab_base,
        "material_adicao": vocab_add,
        "num_classes_base": len(vocab_base) + 1,
        "num_classes_add": len(vocab_add) + 1,
    }
    dir_map = base_dir / "model" / "mappings"
    dir_map.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "X_train_num": torch.tensor(X_train_tab, dtype=torch.float32),
            "X_test_num": torch.tensor(X_test_tab, dtype=torch.float32),
            "X_train_emb_base": torch.tensor(mapear_materiais(X_train["material_base"], vocab_base), dtype=torch.long),
            "X_test_emb_base": torch.tensor(mapear_materiais(X_test["material_base"], vocab_base), dtype=torch.long),
            "X_train_emb_add": torch.tensor(mapear_materiais(X_train["material_adicao"], vocab_add), dtype=torch.long),
            "X_test_emb_add": torch.tensor(mapear_materiais(X_test["material_adicao"], vocab_add), dtype=torch.long),
            "y_train": torch.tensor(y_train_scaled, dtype=torch.float32),
            "y_test": torch.tensor(y_test_scaled, dtype=torch.float32),
        },
        dir_map / "dados_mapping.pt",
    )
    joblib.dump(prep_tab, dir_map / "preprocessor_v1.joblib")
    joblib.dump(mappings, dir_map / "mappings_v1.joblib")
    joblib.dump(y_scaler, dir_map / "yscaler_v1.joblib")

    # --- Salvar TOKENIZAÇÃO (mesmas 78 cols tabulares + n-gramas (2,3), 512 buckets) ---
    tokens = {
        "ngram": {
            "ngram_sizes": NGRAM_SIZES,
            "num_buckets": NUM_BUCKETS,
            "max_ngrams": MAX_NGRAMS,
        }
    }
    dir_tok = base_dir / "model" / "tokenização"
    dir_tok.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "X_train_num": torch.tensor(X_train_tab, dtype=torch.float32),
            "X_test_num": torch.tensor(X_test_tab, dtype=torch.float32),
            "X_train_emb_base": torch.tensor(tokenizar_materiais(X_train["material_base"]), dtype=torch.long),
            "X_test_emb_base": torch.tensor(tokenizar_materiais(X_test["material_base"]), dtype=torch.long),
            "X_train_emb_add": torch.tensor(tokenizar_materiais(X_train["material_adicao"]), dtype=torch.long),
            "X_test_emb_add": torch.tensor(tokenizar_materiais(X_test["material_adicao"]), dtype=torch.long),
            "y_train": torch.tensor(y_train_scaled, dtype=torch.float32),
            "y_test": torch.tensor(y_test_scaled, dtype=torch.float32),
        },
        dir_tok / "dados_token.pt",
    )
    joblib.dump(prep_tab, dir_tok / "preprocessor_v1.joblib")
    joblib.dump(tokens, dir_tok / "token_v1.joblib")
    joblib.dump(y_scaler, dir_tok / "yscaler_v1.joblib")

    print("✅ Datasets in-distribution gerados de forma sincronizada (sem leakage):")
    print(f"   -> encode:      X_train={X_train_enc.shape}, X_test={X_test_enc.shape}")
    print(f"   -> mappings:    X_train={X_train_tab.shape}, base={mappings['num_classes_base']}, add={mappings['num_classes_add']}")
    print(f"   -> tokenização: X_train={X_train_tab.shape}, ngram={NGRAM_SIZES}, buckets={NUM_BUCKETS}\n")


def gerar_datasets_oov(
    df: pd.DataFrame,
    base_dir: Path,
    test_size_ligas: float = 0.2,
    seed: int = 42,
) -> None:
    """
    Gera datasets Out-of-Vocabulary (omissão de material_base e material_adicao)
    para tokenização por n-gramas.

    Garantias contra repetição de ligas:
      1. Sorteio feito sobre chaves normalizadas únicas (agrupa variações de grafia).
      2. Todas as amostras das ligas sorteadas vão para teste (nenhuma fica no treino).
      3. Valores nulos (NaN) permanecem apenas no treino.
      4. Assert bloqueia a gravação caso haja qualquer interseção normalizada.
    """
    cenarios = {
        "oov_base": "material_base",
        "oov_adicao": "material_adicao",
    }

    for nome_cenario, col_material in cenarios.items():
        df_cenario = df.copy()

        # 1) Extrai chaves normalizadas únicas apenas de ligas reais (não-nulas)
        ligas_norm_unicas = sorted(
            {_normalizar_liga(m) for m in df_cenario[col_material].dropna().astype(str)}
        )

        # 2) Sorteia o subconjunto de ligas inéditas para teste
        _, ligas_oov_norm = train_test_split(
            ligas_norm_unicas, test_size=test_size_ligas, random_state=seed
        )
        ligas_oov_set = set(ligas_oov_norm)

        # 3) Separa todas as ocorrências das ligas sorteadas para o conjunto de teste
        mask_test = df_cenario[col_material].apply(
            lambda x: False if pd.isna(x) else _normalizar_liga(str(x)) in ligas_oov_set
        )
        df_train = df_cenario[~mask_test]
        df_test = df_cenario[mask_test]

        # 4) Auditoria rigorosa: garante 0% de sobreposição exata ou por variação de grafia
        treino_norm = {_normalizar_liga(str(x)) for x in df_train[col_material].dropna()}
        teste_norm = {_normalizar_liga(str(x)) for x in df_test[col_material].dropna()}
        sobreposicao = treino_norm & teste_norm
        assert len(sobreposicao) == 0, (
            f"Vazamento de liga detectado em {nome_cenario}: {sobreposicao}"
        )

        X_train, y_train = df_train.drop(columns=TARGET_COLS), df_train[TARGET_COLS]
        X_test, y_test = df_test.drop(columns=TARGET_COLS), df_test[TARGET_COLS]

        # Scalers ajustados EXCLUSIVAMENTE no treino de cada cenário OOV
        y_scaler = PowerTransformer(method="yeo-johnson")
        y_train_scaled = np.ascontiguousarray(y_scaler.fit_transform(y_train), dtype=np.float32)
        y_test_scaled = np.ascontiguousarray(y_scaler.transform(y_test), dtype=np.float32)

        prep_tab = _criar_preprocessor(incluir_materiais_ohe=False)
        X_train_tab = np.ascontiguousarray(prep_tab.fit_transform(X_train), dtype=np.float32)
        X_test_tab = np.ascontiguousarray(prep_tab.transform(X_test), dtype=np.float32)

        ligas_oov_originais = sorted(df_test[col_material].dropna().astype(str).unique())
        tokens = {
            "ngram": {
                "ngram_sizes": NGRAM_SIZES,
                "num_buckets": NUM_BUCKETS,
                "max_ngrams": MAX_NGRAMS,
            },
            "cenario_oov": nome_cenario,
            "coluna_omitida": col_material,
            "ligas_oov": ligas_oov_originais,
        }

        dir_out = base_dir / "model" / "tokenização" / nome_cenario
        dir_out.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "X_train_num": torch.tensor(X_train_tab, dtype=torch.float32),
                "X_test_num": torch.tensor(X_test_tab, dtype=torch.float32),
                "X_train_emb_base": torch.tensor(tokenizar_materiais(X_train["material_base"]), dtype=torch.long),
                "X_test_emb_base": torch.tensor(tokenizar_materiais(X_test["material_base"]), dtype=torch.long),
                "X_train_emb_add": torch.tensor(tokenizar_materiais(X_train["material_adicao"]), dtype=torch.long),
                "X_test_emb_add": torch.tensor(tokenizar_materiais(X_test["material_adicao"]), dtype=torch.long),
                "y_train": torch.tensor(y_train_scaled, dtype=torch.float32),
                "y_test": torch.tensor(y_test_scaled, dtype=torch.float32),
            },
            dir_out / f"dados_{nome_cenario}.pt",
        )
        joblib.dump(prep_tab, dir_out / "preprocessor_v1.joblib")
        joblib.dump(tokens, dir_out / "token_v1.joblib")
        joblib.dump(y_scaler, dir_out / "yscaler_v1.joblib")

        print(f"✅ Cenário {nome_cenario} gerado (0% vazamento confirmado):")
        print(f"   -> Treino: {len(df_train)} amostras | Teste OOV: {len(df_test)} amostras")
        print(f"   -> Ligas inéditas ({len(ligas_oov_originais)}): {ligas_oov_originais}\n")


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    caminho_csv = base_dir / "data" / "processed" / "dados_preprocessados.csv"
    df = pd.read_csv(caminho_csv)

    gerar_todos_os_datasets(df, base_dir=base_dir, test_size=0.1, seed=42)
    gerar_datasets_oov(df, base_dir=base_dir, test_size_ligas=0.2, seed=42)


if __name__ == "__main__":
    main()