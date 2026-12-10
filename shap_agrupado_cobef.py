"""
SHAP Agrupado por Bloco Físico — Modelo de Tokenização (COBEF 2027)
--------------------------------------------------------------------
Calcula Valores de Shapley intervencionais agrupados por bloco físico
diretamente sobre o `modelo_tokenizacao.onnx` (sem exigir diferenciação
nos índices inteiros de n-gramas e sem precisar instalar pacotes extras).

Como rodar (na raiz do repositório welding-optuna-pytorch):
    python shap_agrupado_cobef.py

Saídas:
    - Tabela de ranking no terminal (% de importância em V, A e Velocidade)
    - shap_agrupado_cobef.json
    - figuras_cobef/fig_shap_agrupado_teste.png (16 cm, 300 DPI)
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

# =============================================================================
# CONFIGURAÇÕES (ajuste se algum caminho no seu repositório for diferente)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
TOKEN_DIR = BASE_DIR / "model" / "tokenização"
ONNX_PATH = TOKEN_DIR / "modelo_tokenizacao.onnx"
PT_PATH = TOKEN_DIR / "dados_token.pt"
PREPROC_PATH = TOKEN_DIR / "preprocessor_v1.joblib"
YSCALER_PATH = TOKEN_DIR / "yscaler_v1.joblib"

OUT_JSON = BASE_DIR / "shap_agrupado_cobef.json"
OUT_FIG_DIR = BASE_DIR / "figuras_cobef"
OUT_FIG = OUT_FIG_DIR / "fig_shap_agrupado_teste.png"

SEED = 42
N_BACKGROUND = 30      # amostras de treino usadas como referência intervencional
N_PERMUTATIONS = 48    # pares antitéticos (48 * 2 = 96 permutações por amostra)
BATCH_SIZE = 2048      # tamanho de lote na inferência ONNX

ALVOS = ["Tensão (V)", "Corrente (A)", "Velocidade (mm/min)"]


# =============================================================================
# 1. UTILITÁRIOS DE CARREGAMENTO E NORMALIZAÇÃO DE NOMES
# =============================================================================
def _norm_str(texto: str) -> str:
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFKD", texto.lower())
        if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9_]+", "_", sem_acento).strip("_")


def _to_numpy(obj) -> np.ndarray:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    return np.asarray(obj)


def _buscar_chave(dados: dict, candidatas: List[str], obrigatoria: bool = True):
    mapa = {k.lower(): k for k in dados.keys()}
    for cand in candidatas:
        if cand.lower() in mapa:
            return dados[mapa[cand.lower()]]
    if obrigatoria:
        raise KeyError(
            f"Não encontrei nenhuma das chaves {candidatas} em {PT_PATH.name}. "
            f"Chaves disponíveis: {list(dados.keys())}"
        )
    return None


def carregar_dados_tokenizacao(pt_path: Path) -> Dict[str, np.ndarray]:
    """Carrega X_train/X_test (tabular + sequências de base e adição)."""
    dados = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(dados, dict):
        raise TypeError(f"Esperava um dict em {pt_path}, mas recebi {type(dados)}.")

    # Tenta chaves separadas de treino/teste; se não houver, faz split 80/20 fixo
    x_tr_num = _buscar_chave(
        dados, ["X_train_num", "x_train_num", "X_num_train", "X_train"], obrigatoria=False
    )
    if x_tr_num is not None:
        return {
            "train_num": _to_numpy(x_tr_num).astype(np.float32),
            "test_num": _to_numpy(
                _buscar_chave(dados, ["X_test_num", "x_test_num", "X_num_test", "X_test"])
            ).astype(np.float32),
            "train_base": _to_numpy(
                _buscar_chave(
                    dados,
                    ["X_train_emb_base", "X_train_base", "x_train_material_base", "base_train"],
                )
            ).astype(np.int64),
            "test_base": _to_numpy(
                _buscar_chave(
                    dados,
                    ["X_test_emb_base", "X_test_base", "x_test_material_base", "base_test"],
                )
            ).astype(np.int64),
            "train_add": _to_numpy(
                _buscar_chave(
                    dados,
                    [
                        "X_train_emb_add",
                        "X_train_emb_adicao",
                        "X_train_add",
                        "X_train_adicao",
                        "x_train_material_add",
                        "add_train",
                        "adicao_train",
                    ],
                )
            ).astype(np.int64),
            "test_add": _to_numpy(
                _buscar_chave(
                    dados,
                    [
                        "X_test_emb_add",
                        "X_test_emb_adicao",
                        "X_test_add",
                        "X_test_adicao",
                        "x_test_material_add",
                        "add_test",
                        "adicao_test",
                    ],
                )
            ).astype(np.int64),
        }

    # Fallback: dataset único sem split prévio
    x_num = _to_numpy(_buscar_chave(dados, ["X_num", "x_num", "X"])).astype(np.float32)
    x_base = _to_numpy(
        _buscar_chave(dados, ["X_emb_base", "x_material_base", "X_base"])
    ).astype(np.int64)
    x_add = _to_numpy(
        _buscar_chave(
            dados, ["X_emb_add", "X_emb_adicao", "x_material_add", "X_add", "X_adicao"]
        )
    ).astype(np.int64)

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(x_num))
    corte = int(0.8 * len(x_num))
    tr_idx, te_idx = idx[:corte], idx[corte:]
    return {
        "train_num": x_num[tr_idx],
        "test_num": x_num[te_idx],
        "train_base": x_base[tr_idx],
        "test_base": x_base[te_idx],
        "train_add": x_add[tr_idx],
        "test_add": x_add[te_idx],
    }


def extrair_nomes_features(preproc_path: Path, n_cols: int) -> List[str]:
    if not preproc_path.exists():
        print(f"[AVISO] {preproc_path.name} não encontrado. Usando nomes genéricos.")
        return [f"col_{i}" for i in range(n_cols)]

    preproc = joblib.load(preproc_path)
    if hasattr(preproc, "get_feature_names_out"):
        nomes = [str(n) for n in preproc.get_feature_names_out()]
        if len(nomes) == n_cols:
            return nomes
        print(
            f"[AVISO] preprocessor retornou {len(nomes)} nomes, mas X_num tem {n_cols} colunas. "
            "Ajustando para o menor tamanho."
        )
        if len(nomes) > n_cols:
            return nomes[:n_cols]
        return nomes + [f"col_{i}" for i in range(len(nomes), n_cols)]
    return [f"col_{i}" for i in range(n_cols)]


# =============================================================================
# 2. AGRUPAMENTO DAS 78 COLUNAS TABULARES EM BLOCOS FÍSICOS DE SOLDAGEM
#    (ordem de prioridade: regras mais específicas primeiro para evitar colisões)
# =============================================================================
REGRAS_BLOCOS: List[Tuple[str, List[str]]] = [
    ("Ciclo Térmico", [
        "pre_aquec", "preaquec", "interpasse", "temperatura",
        "tratamento", "ttat", "pwht", "alivio",
    ]),
    ("Processo de Soldagem", [
        "processo", "process", "gtaw", "smaw", "fcaw", "gmaw", "tig",
    ]),
    ("Diâmetro do Consumível", [
        "diametro_arame", "diametro_consumivel", "diametro_eletrodo", "bitola",
    ]),
    ("Espessura e Geometria", [
        "espessura", "diametro_base", "tipo_peca", "chanfro", "nariz",
        "abertura", "raiz", "angulo", "junta", "geometria",
        "cobre", "backing", "goivagem",
    ]),
    ("Gás de Proteção", [
        "gas", "tocha_", "purga", "argonio", "co2", "helio", "nitrogenio",
        "oxigenio", "hidrogenio", "vazao", "pureza", "protecao",
    ]),
    ("P-Number / Família Base", [
        "pnumber", "p_number", "pnum", "fnumber", "f_number", "grupo",
    ]),
    ("Posição e Etapa do Passe", [
        "posicao", "passe", "enchimento", "acabamento", "progressao",
        "polaridade", "corrente_tipo", "pulsad",
    ]),
    ("Normas de Referência", [
        "normas_referencia", "norma",
    ]),
]


def agrupar_colunas_fisicas(nomes_features: List[str]) -> Dict[str, List[int]]:
    """Mapeia cada índice de X_num para um bloco físico legível."""
    blocos: Dict[str, List[int]] = {}
    for idx, nome in enumerate(nomes_features):
        norm = _norm_str(nome)
        # Remove prefixos padrão do ColumnTransformer (num__, onehot__, gases__, etc.)
        sem_pref = re.sub(r"^(num|cat|ohe|onehot|gas|gases|pass|remainder)__", "", norm)
        bloco_escolhido = "Outros Atributos Tabulares"
        for nome_bloco, palavras in REGRAS_BLOCOS:
            if any(p in sem_pref for p in palavras):
                bloco_escolhido = nome_bloco
                break
        blocos.setdefault(bloco_escolhido, []).append(idx)
    return blocos


# =============================================================================
# 3. WRAPPER ONNX + SHAPLEY INTERVENCIONAL POR BLOCO
# =============================================================================
class ModeloOnnxTokenizacao:
    def __init__(self, onnx_path: Path):
        self.sess = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        inputs = self.sess.get_inputs()
        if len(inputs) != 3:
            raise ValueError(
                f"Esperava 3 entradas no ONNX (tabular, base, adição), mas encontrei "
                f"{len(inputs)}: {[i.name for i in inputs]}"
            )

        self.name_num = None
        int_inputs = []
        for inp in inputs:
            if "float" in inp.type.lower():
                self.name_num = inp.name
            else:
                int_inputs.append(inp.name)

        if self.name_num is None or len(int_inputs) != 2:
            self.name_num, self.name_base, self.name_add = [i.name for i in inputs]
        else:
            base_cand = [n for n in int_inputs if "base" in n.lower()]
            add_cand = [n for n in int_inputs if ("add" in n.lower() or "adic" in n.lower())]
            if len(base_cand) == 1 and len(add_cand) == 1:
                self.name_base = base_cand[0]
                self.name_add = add_cand[0]
            else:
                self.name_base, self.name_add = int_inputs[0], int_inputs[1]

        print(
            f"[ONNX] Entradas mapeadas -> tabular='{self.name_num}', "
            f"base='{self.name_base}', adicao='{self.name_add}'"
        )

    def predict(
        self, x_num: np.ndarray, x_base: np.ndarray, x_add: np.ndarray
    ) -> np.ndarray:
        n = len(x_num)
        preds = []
        for i in range(0, n, BATCH_SIZE):
            out = self.sess.run(
                None,
                {
                    self.name_num: x_num[i : i + BATCH_SIZE].astype(np.float32),
                    self.name_base: x_base[i : i + BATCH_SIZE].astype(np.int64),
                    self.name_add: x_add[i : i + BATCH_SIZE].astype(np.int64),
                },
            )[0]
            preds.append(out)
        return np.vstack(preds)


def calcular_shap_agrupado(
    modelo: ModeloOnnxTokenizacao,
    dados: Dict[str, np.ndarray],
    blocos_tabulares: Dict[str, List[int]],
    n_bg: int = N_BACKGROUND,
    n_perm: int = N_PERMUTATIONS,
    seed: int = SEED,
) -> Tuple[List[str], np.ndarray]:
    """
    Calcula Valores de Shapley intervencionais por bloco usando amostragem
    de permutações antitéticas (Castro et al., 2009 / SHAP Partition/Permutation).

    Retorna:
        nomes_blocos: lista de K blocos (blocos tabulares + Base + Adição)
        shap_vals: array (N_test, K, 3) no espaço normalizado (Yeo-Johnson)
    """
    rng = np.random.default_rng(seed)

    blocos: List[Tuple[str, str, List[int] | None]] = [
        ("Material de Base (Emb.)", "base", None),
        ("Material de Adição (Emb.)", "add", None),
    ]
    for nome_b, cols in blocos_tabulares.items():
        blocos.append((nome_b, "tab", cols))

    k = len(blocos)
    n_test = len(dados["test_num"])

    bg_idx = rng.choice(len(dados["train_num"]), size=min(n_bg, len(dados["train_num"])), replace=False)
    bg_num = dados["train_num"][bg_idx]
    bg_base = dados["train_base"][bg_idx]
    bg_add = dados["train_add"][bg_idx]

    shap_vals = np.zeros((n_test, k, 3), dtype=np.float64)

    total_avaliacoes = n_perm * 2
    for i in range(n_test):
        x_num_i = dados["test_num"][i]
        x_base_i = dados["test_base"][i]
        x_add_i = dados["test_add"][i]

        perms = []
        for _ in range(n_perm):
            p = rng.permutation(k)
            perms.append(p)
            perms.append(p[::-1])

        bg_choices = rng.integers(0, len(bg_idx), size=total_avaliacoes)

        n_estados = total_avaliacoes * (k + 1)
        buf_num = np.empty((n_estados, x_num_i.shape[0]), dtype=np.float32)
        buf_base = np.empty((n_estados, x_base_i.shape[0]), dtype=np.int64)
        buf_add = np.empty((n_estados, x_add_i.shape[0]), dtype=np.int64)

        pos = 0
        for p_idx, perm in enumerate(perms):
            b = bg_choices[p_idx]
            cur_num = bg_num[b].copy()
            cur_base = bg_base[b].copy()
            cur_add = bg_add[b].copy()

            buf_num[pos] = cur_num
            buf_base[pos] = cur_base
            buf_add[pos] = cur_add
            pos += 1

            for bloco_id in perm:
                _, tipo, cols = blocos[bloco_id]
                if tipo == "base":
                    cur_base = x_base_i
                elif tipo == "add":
                    cur_add = x_add_i
                else:
                    cur_num[cols] = x_num_i[cols]

                buf_num[pos] = cur_num
                buf_base[pos] = cur_base
                buf_add[pos] = cur_add
                pos += 1

        preds = modelo.predict(buf_num, buf_base, buf_add).reshape(total_avaliacoes, k + 1, 3)

        contrib = np.zeros((k, 3), dtype=np.float64)
        for p_idx, perm in enumerate(perms):
            diffs = preds[p_idx, 1:, :] - preds[p_idx, :-1, :]
            for step, bloco_id in enumerate(perm):
                contrib[bloco_id] += diffs[step]

        shap_vals[i] = contrib / total_avaliacoes

        if (i + 1) % 35 == 0 or (i + 1) == n_test:
            print(f"  Progresso SHAP: {i + 1}/{n_test} amostras de teste...")

    nomes_blocos = [b[0] for b in blocos]
    return nomes_blocos, shap_vals


# =============================================================================
# 4. PLOTAGEM COMPACTA (PADRÃO COBEF: 16 cm, TIMES NEW ROMAN, 300 DPI)
# =============================================================================
def plotar_shap_agrupado(
    nomes_blocos: List[str],
    pct_por_alvo: np.ndarray,
    out_path: Path,
):
    """
    pct_por_alvo: shape (K, 3) com % de importância relativa por alvo.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    media = pct_por_alvo.mean(axis=1)
    ordem = np.argsort(media)
    nomes_ord = [nomes_blocos[i] for i in ordem]
    vals_ord = pct_por_alvo[ordem]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    })

    fig, ax = plt.subplots(figsize=(6.3, 2.75), dpi=300)  # 16 cm x ~7 cm

    y = np.arange(len(nomes_ord))
    h = 0.25
    cores = ["#1B4965", "#E07A5F", "#2A9D8F"]  # Tensão, Corrente, Velocidade

    ax.barh(y + h, vals_ord[:, 0], height=h, color=cores[0], label=ALVOS[0])
    ax.barh(y, vals_ord[:, 1], height=h, color=cores[1], label=ALVOS[1])
    ax.barh(y - h, vals_ord[:, 2], height=h, color=cores[2], label=ALVOS[2])

    ax.set_yticks(y)
    ax.set_yticklabels(nomes_ord)
    for tick_label in ax.get_yticklabels():
        if "Emb." in tick_label.get_text():
            tick_label.set_fontweight("bold")
            tick_label.set_color("#1B4965")

    ax.set_xlabel("Importância relativa média — |SHAP| agrupado (%)")
    ax.set_xlim(0, min(100, float(vals_ord.max()) * 1.18))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        ncol=1,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5. EXECUÇÃO PRINCIPAL
# =============================================================================
def main():
    print("=" * 74)
    print("  SHAP AGRUPADO POR BLOCO FÍSICO — TOKENIZAÇÃO (COBEF 2027)")
    print("=" * 74)

    dados = carregar_dados_tokenizacao(PT_PATH)
    n_cols = dados["train_num"].shape[1]
    print(
        f"[DADOS] Treino: {len(dados['train_num'])} | Teste: {len(dados['test_num'])} "
        f"| Colunas tabulares: {n_cols}"
    )

    nomes_features = extrair_nomes_features(PREPROC_PATH, n_cols)
    blocos_tab = agrupar_colunas_fisicas(nomes_features)

    print("\n[MAPEAMENTO DE BLOCOS TABULARES]")
    for nome_b, cols in blocos_tab.items():
        exemplos = ", ".join(nomes_features[c] for c in cols[:5])
        sufixo = f" ... (+{len(cols) - 5})" if len(cols) > 5 else ""
        print(f"  - {nome_b:<28s} ({len(cols):2d} cols): {exemplos}{sufixo}")

    modelo = ModeloOnnxTokenizacao(ONNX_PATH)
    print(
        f"\n[SHAP] Rodando {N_PERMUTATIONS * 2} permutações antitéticas/amostra "
        f"(background={N_BACKGROUND})..."
    )
    nomes_blocos, shap_vals = calcular_shap_agrupado(modelo, dados, blocos_tab)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)  # (K, 3)
    pct_por_alvo = 100.0 * mean_abs / np.maximum(mean_abs.sum(axis=0, keepdims=True), 1e-12)
    media_geral = pct_por_alvo.mean(axis=1)
    ordem_desc = np.argsort(-media_geral)

    print("\n" + "=" * 74)
    print("  RANKING DE IMPORTÂNCIA RELATIVA (% DO |SHAP| TOTAL POR ALVO)")
    print("=" * 74)
    print(f"{'Bloco Físico':<30s} | {'Tensão':>8s} | {'Corrente':>8s} | {'Veloc.':>8s} | {'Média':>8s}")
    print("-" * 74)

    resumo_json = []
    for idx in ordem_desc:
        linha = {
            "bloco": nomes_blocos[idx],
            "tensao_pct": round(float(pct_por_alvo[idx, 0]), 2),
            "corrente_pct": round(float(pct_por_alvo[idx, 1]), 2),
            "velocidade_pct": round(float(pct_por_alvo[idx, 2]), 2),
            "media_pct": round(float(media_geral[idx]), 2),
            "mean_abs_yj": [round(float(v), 5) for v in mean_abs[idx]],
        }
        resumo_json.append(linha)
        print(
            f"{linha['bloco']:<30s} | "
            f"{linha['tensao_pct']:7.2f}% | "
            f"{linha['corrente_pct']:7.2f}% | "
            f"{linha['velocidade_pct']:7.2f}% | "
            f"{linha['media_pct']:7.2f}%"
        )

    emb_idx = [i for i, n in enumerate(nomes_blocos) if "Emb." in n]
    emb_soma = pct_por_alvo[emb_idx].sum(axis=0)
    print("-" * 74)
    print(
        f"{'TOTAL EMBEDDINGS (Base+Adição)':<30s} | "
        f"{emb_soma[0]:7.2f}% | {emb_soma[1]:7.2f}% | {emb_soma[2]:7.2f}% | "
        f"{emb_soma.mean():7.2f}%"
    )
    print("=" * 74)

    OUT_JSON.write_text(
        json.dumps(
            {
                "n_test": int(len(dados["test_num"])),
                "n_background": N_BACKGROUND,
                "n_permutations_total": N_PERMUTATIONS * 2,
                "ranking": resumo_json,
                "total_embeddings_pct": {
                    "tensao": round(float(emb_soma[0]), 2),
                    "corrente": round(float(emb_soma[1]), 2),
                    "velocidade": round(float(emb_soma[2]), 2),
                    "media": round(float(emb_soma.mean()), 2),
                },
                "mapeamento_colunas": {
                    k: [nomes_features[c] for c in v] for k, v in blocos_tab.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    plotar_shap_agrupado(nomes_blocos, pct_por_alvo, OUT_FIG)
    print(f"\n[OK] JSON salvo em:   {OUT_JSON}")
    print(f"[OK] Figura salva em: {OUT_FIG}")


if __name__ == "__main__":
    main()