#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gerador de Visualizações para o Artigo COBEF 2027
=================================================
Gera as figuras (300 DPI) propostas para as Seções 2 e 3:
  - Fig 1: Diagrama do pipeline de tokenização por n-gramas e feature hashing ("A106")
  - Fig 2: Esquema da arquitetura Multi-Head / MTL (TroncoMTL)
  - Fig 3: Slope chart de generalização (5-Fold CV / Holdout vs. OOV Adição vs. OOV Base)
  - Fig 4: Projeção 2D (PCA) do espaço latente dos embeddings (Treino vs. OOV)
  - Fig 5: Gráficos de paridade (Predito vs. Real) com bandas normativas
  - Fig 6: Distribuição de erro percentual no Aporte Térmico (Heat Input ±25%)
  - Fig 7: Importância de variáveis por grupos (Grouped SHAP)
  - Fig 8: Desempenho (MAE) por processo (TIG, ER, FCAW) e etapa do passe

Uso:
  # Gerar figuras prontas (diagramas, slope chart do artigo e Grouped SHAP)
  python gerar_visualizacoes_cobef2027.py --outdir ./figuras_cobef

  # Testar o layout de TODAS as 8 figuras usando dados sintéticos nas figuras que dependem de predições
  python gerar_visualizacoes_cobef2027.py --demo --outdir ./figuras_cobef_demo

  # Para usar seus dados reais nas Figs 4, 5, 6 e 8, carregue seu JSON/CSV/NPZ na função `carregar_dados_reais()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# =============================================================================
# CONFIGURAÇÃO GLOBAL DE ESTILO (Padrão Publicação / COBEF 300 DPI)
# =============================================================================
PALETTE = {
    "onehot": "#4E79A7",      # Azul
    "entity": "#E15759",      # Coral / Vermelho
    "ngram": "#1B9E77",       # Verde-esmeralda (destaque do método proposto)
    "navy": "#1B365D",        # Azul-marinho para caixas/diagramas
    "slate": "#4A5568",       # Cinza-ardósia
    "light_bg": "#F7FAFC",    # Fundo suave de blocos
    "band": "#CBD5E0",        # Faixa de tolerância
    "accent": "#D95F02",      # Laranja para destaques/limites
}


def configurar_estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def _add_box(ax, x, y, w, h, title, subtitle="", facecolor="#F7FAFC", edgecolor="#1B365D", title_color="#1B365D"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.4
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=8, color="#2D3748")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=title_color)


def _add_arrow(ax, x1, y1, x2, y2, color="#4A5568"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color, linewidth=1.3, mutation_scale=1.0
    )
    ax.add_patch(arr)


# =============================================================================
# FIGURA 1: Diagrama do Pipeline de Tokenização + Feature Hashing (Seção 2.2)
# =============================================================================
def fig1_pipeline_tokenizacao(outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    steps = [
        (0.2, 1.0, 1.7, 1.2, "1. Entrada Bruta", 'Ex.: "A106"\n(Metal de base/adição)', "#EDF2F7", "#2D3748"),
        (2.3, 1.0, 1.9, 1.2, "2. Normalização", 'Maiúsculas + delimitação\ns\' = "<A106>"', "#EBF8FF", "#2B6CB0"),
        (4.6, 1.0, 2.2, 1.2, "3. N-gramas (Eq. 1)", "Subtokens:\n<A, 1, 0, 6>, <A, A1, 10, 06, 6>", "#E6FFFA", "#1B9E77"),
        (7.2, 1.0, 2.1, 1.2, "4. Feature Hashing", "h(g) = 1 + (CRC32(g) mod B)\nVetor fixo L=128 + PAD_IDX", "#FFFBEB", "#B7791F"),
        (9.7, 1.0, 2.0, 1.2, "5. Entity Embedding", "Matriz treinável E ∈ ℝ^(B+1×16)\ne_b, e_f ∈ ℝ^16", "#F0FFF4", "#276749"),
    ]

    for x, y, w, h, title, sub, fc, ec in steps:
        _add_box(ax, x, y, w, h, title, sub, facecolor=fc, edgecolor=ec, title_color=ec)

    arrow_xs = [(1.92, 2.28), (4.22, 4.58), (6.82, 7.18), (9.32, 9.68)]
    for x1, x2 in arrow_xs:
        _add_arrow(ax, x1, 1.6, x2, 1.6)

    ax.text(6.0, 2.8, "Pipeline de Representação Morfológica por N-gramas de Caracteres e Hashing Determinístico",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#1A202C")
    ax.text(6.0, 0.35,
            "Vantagem OOV: ligas inéditas compartilham radicais (ex.: A106 ↔ A105 / A516) sem depender de vocabulário fechado.",
            ha="center", va="center", fontsize=8.5, style="italic", color="#4A5568")

    out = outdir / "fig1_pipeline_tokenizacao.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 2: Esquema da Arquitetura Multi-Head / MTL (Seção 2.3)
# =============================================================================
def fig2_arquitetura_mtl(outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    ax.text(5.25, 4.2, "Arquitetura Multitarefa (Hard Parameter Sharing) — TroncoMTL",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#1A202C")

    # Entradas
    _add_box(ax, 0.3, 2.8, 2.2, 0.9, "Variáveis Tabulares", "13 contínuas + 13 One-Hot\n(x_tab ∈ ℝ^78)", "#EDF2F7", "#2D3748")
    _add_box(ax, 0.3, 1.6, 2.2, 0.9, "Embedding Metal Base", "e_b ∈ ℝ^16\n(72 ligas / N-gramas)", "#E6FFFA", "#1B9E77")
    _add_box(ax, 0.3, 0.4, 2.2, 0.9, "Embedding Metal Adição", "e_f ∈ ℝ^16\n(71 consumíveis / N-gramas)", "#E6FFFA", "#1B9E77")

    # Concatenação
    _add_box(ax, 3.0, 1.5, 1.7, 1.1, "Concatenação", "x = [x_tab || e_b || e_f]\nx ∈ ℝ^110", "#EBF8FF", "#2B6CB0")

    # Tronco compartilhado
    _add_box(ax, 5.2, 1.35, 2.0, 1.4, "Tronco Compartilhado", "Camadas Densas (2×64)\nSiLU + BatchNorm + Dropout", "#EBF4FF", "#1B365D")

    # Cabeças especializadas
    _add_box(ax, 7.8, 2.9, 2.3, 0.9, "Cabeça Tensão (U)", "64 → 32 → 1 (V)\nPeso w_U = 0,05", "#FFF5F5", "#C53030")
    _add_box(ax, 7.8, 1.6, 2.3, 0.9, "Cabeça Corrente (I)", "64 → 32 → 1 (A)\nPeso w_I = 0,15", "#FFFBEB", "#B7791F")
    _add_box(ax, 7.8, 0.3, 2.3, 0.9, "Cabeça Velocidade (v)", "64 → 32 → 1 (mm/min)\nPeso w_v = 0,8", "#F0FFF4", "#276749")

    # Setas
    for y_in in (3.25, 2.05, 0.85):
        _add_arrow(ax, 2.52, y_in, 2.98, 2.05)
    _add_arrow(ax, 4.72, 2.05, 5.18, 2.05)
    for y_out in (3.35, 2.05, 0.75):
        _add_arrow(ax, 7.22, 2.05, 7.78, y_out)

    ax.text(8.95, 0.05, "Perda Total: L = 0,05·L_I + 0,15·L_U + 0,8·L_v (alvo transformado por Yeo-Johnson)",
            ha="center", va="center", fontsize=8, style="italic", color="#4A5568")

    out = outdir / "fig2_arquitetura_mtl.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 3: Slope Chart de Generalização (Dados Reais das Tabelas 1 e 2)
# =============================================================================
def fig3_slope_generalizacao(outdir: Path) -> Path:
    # Valores exatos extraídos das Tabelas 1 e 2 do artigo
    cenarios = ["5-Fold CV\n(Geral)", "Holdout\n(In-Distribution)", "OOV Adição\n(16 ligas)", "OOV Base\n(14 ligas)"]
    dados = {
        "One-Hot (encode)": [0.7789, 0.7616, 0.6224, 0.5843],
        "Entity Emb. (mappings)": [0.7793, 0.7849, 0.6015, 0.5749],
        "N-gram (tokenização)": [0.7804, 0.7941, 0.6715, 0.5888],
    }
    cores = {
        "One-Hot (encode)": PALETTE["onehot"],
        "Entity Emb. (mappings)": PALETTE["entity"],
        "N-gram (tokenização)": PALETTE["ngram"],
    }
    marcadores = {
        "One-Hot (encode)": "s",
        "Entity Emb. (mappings)": "^",
        "N-gram (tokenização)": "o",
    }

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(cenarios))

    for nome, vals in dados.items():
        lw = 2.8 if "N-gram" in nome else 1.8
        z = 4 if "N-gram" in nome else 2
        ax.plot(x, vals, marker=marcadores[nome], linewidth=lw, markersize=7.5,
                color=cores[nome], label=nome, zorder=z)

        # Anotações numéricas nos extremos e no ponto OOV Adição
        for idx in [0, 1, 2, 3]:
            offset_y = 0.012 if "N-gram" in nome else (-0.018 if "Entity" in nome else 0.008)
            if idx == 1 and "One-Hot" in nome:
                offset_y = -0.020
            if idx == 3 and "One-Hot" in nome:
                offset_y = -0.003
            if idx == 3 and "Entity" in nome:
                offset_y = -0.020
            ax.annotate(
                f"{vals[idx]:.4f}",
                (x[idx], vals[idx] + offset_y),
                ha="center", va="center", fontsize=8,
                fontweight="bold" if "N-gram" in nome else "normal",
                color=cores[nome]
            )

    ax.axvspan(1.5, 3.3, color="#EDF2F7", alpha=0.6, zorder=0)
    ax.text(2.4, 0.835, "Cenário Out-of-Vocabulary (Materiais Inéditos)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#4A5568")

    ax.set_xticks(x)
    ax.set_xticklabels(cenarios)
    ax.set_ylim(0.52, 0.86)
    ax.set_ylabel("Coeficiente de Determinação ($R^2$)")
    ax.set_title("Degradação de Desempenho: Cenário Conhecido vs. Materiais Inéditos (OOV)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E0", loc="lower left")

    out = outdir / "fig3_slope_generalizacao.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 4: Projeção 2D (PCA) do Espaço Latente (Embeddings Treino vs. OOV)
# =============================================================================
def fig4_espaco_latente_pca(
    outdir: Path,
    emb_entity_treino: np.ndarray,
    emb_entity_unk: np.ndarray,
    emb_ngram_treino: np.ndarray,
    emb_ngram_oov: np.ndarray,
    labels_oov: list[str],
    demo: bool = False,
) -> Path:
    def pca_2d(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        return Xc @ vt[:2].T

    # Projeta ambos os espaços em 2D
    all_ent = np.vstack([emb_entity_treino, emb_entity_unk])
    p_ent = pca_2d(all_ent)
    p_ent_tr, p_ent_oov = p_ent[:len(emb_entity_treino)], p_ent[len(emb_entity_treino):]

    all_ng = np.vstack([emb_ngram_treino, emb_ngram_oov])
    p_ng = pca_2d(all_ng)
    p_ng_tr, p_ng_oov = p_ng[:len(emb_ngram_treino)], p_ng[len(emb_ngram_treino):]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # Painel A: Entity Embeddings (colapso no UNK)
    ax = axes[0]
    ax.scatter(p_ent_tr[:, 0], p_ent_tr[:, 1], s=32, alpha=0.65, color=PALETTE["onehot"], label="Ligas de Treino")
    ax.scatter(p_ent_oov[:, 0], p_ent_oov[:, 1], s=110, marker="X", color=PALETTE["entity"],
               edgecolor="black", linewidth=0.8, label="Todas as Ligas OOV (UNK = 0)", zorder=5)
    ax.annotate("Colapso em UNK=0", xy=(p_ent_oov[0, 0], p_ent_oov[0, 1]),
                xytext=(p_ent_oov[0, 0] + 0.3, p_ent_oov[0, 1] + 0.35),
                arrowprops=dict(arrowstyle="->", color=PALETTE["entity"]),
                fontsize=8.5, fontweight="bold", color=PALETTE["entity"])
    ax.set_title("(a) Entity Embeddings Tradicionais")
    ax.set_xlabel("Componente Principal 1")
    ax.set_ylabel("Componente Principal 2")
    ax.legend(loc="best", frameon=True)

    # Painel B: N-gram Embeddings (preservação de vizinhança)
    ax = axes[1]
    ax.scatter(p_ng_tr[:, 0], p_ng_tr[:, 1], s=32, alpha=0.55, color=PALETTE["onehot"], label="Ligas de Treino")
    ax.scatter(p_ng_oov[:, 0], p_ng_oov[:, 1], s=75, marker="D", color=PALETTE["ngram"],
               edgecolor="black", linewidth=0.7, label="Ligas OOV (Inéditas)", zorder=5)
    for i, txt in enumerate(labels_oov[:6]):
        ax.annotate(txt, (p_ng_oov[i, 0], p_ng_oov[i, 1]), xytext=(4, 4),
                    textcoords="offset points", fontsize=7.5, color="#1A202C")
    ax.set_title("(b) Embeddings por N-gramas de Caracteres")
    ax.set_xlabel("Componente Principal 1")
    ax.set_ylabel("Componente Principal 2")
    ax.legend(loc="best", frameon=True)

    titulo = "Projeção 2D (PCA) do Espaço Latente: Materiais Conhecidos vs. Inéditos"
    if demo:
        titulo += " [DEMO - DADOS SINTÉTICOS]"
    fig.suptitle(titulo, fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = outdir / "fig4_espaco_latente_pca.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 5: Gráficos de Paridade (Predito vs. Real) com Bandas Normativas
# =============================================================================
def fig5_paridade_normativa(
    outdir: Path,
    y_true: dict[str, np.ndarray],
    y_pred: dict[str, np.ndarray],
    demo: bool = False,
) -> Path:
    specs = [
        ("tensao", "Tensão do Arco (V)", 2.0, "±2,0 V"),
        ("corrente", "Corrente de Soldagem (A)", 20.0, "±20 A"),
        ("velocidade", "Velocidade de Soldagem (mm/min)", 35.0, "±35 mm/min"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    for ax, (key, label, tol, tol_txt) in zip(axes, specs):
        yt = y_true[key]
        yp = y_pred[key]
        vmin = min(yt.min(), yp.min())
        vmax = max(yt.max(), yp.max())
        grid = np.linspace(vmin, vmax, 100)

        ax.fill_between(grid, grid - tol, grid + tol, color=PALETTE["band"], alpha=0.45,
                        label=f"Banda de tolerância ({tol_txt})")
        ax.plot(grid, grid, "--", color="#2D3748", linewidth=1.2, label="Ideal (y = x)")
        ax.scatter(yt, yp, s=22, alpha=0.72, color=PALETTE["ngram"], edgecolor="white", linewidth=0.3)

        dentro = np.mean(np.abs(yp - yt) <= tol) * 100
        mae = np.mean(np.abs(yp - yt))
        ax.text(0.05, 0.93, f"MAE = {mae:.2f}\nDentro da banda: {dentro:.1f}%",
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E0"))

        ax.set_title(label)
        ax.set_xlabel("Valor Real")
        ax.set_ylabel("Valor Predito (N-gram)")
        ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    titulo = "Paridade (Predito vs. Real) no Cenário OOV — Modelo N-gram"
    if demo:
        titulo += " [DEMO - DADOS SINTÉTICOS]"
    fig.suptitle(titulo, fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()

    out = outdir / "fig5_paridade_normativa.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 6: Distribuição do Erro de Aporte Térmico (Heat Input)
# =============================================================================
def fig6_erro_aporte_termico(
    outdir: Path,
    hi_err_pct: dict[str, np.ndarray],
    demo: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ordem = ["One-Hot (encode)", "Entity Emb. (mappings)", "N-gram (tokenização)"]
    cores = [PALETTE["onehot"], PALETTE["entity"], PALETTE["ngram"]]

    ax.axvspan(-25, 25, color="#EDF2F7", alpha=0.8, label="Faixa operacional (±25%)")
    ax.axvline(0, color="#2D3748", linestyle="--", linewidth=1.1)

    bins = np.linspace(-65, 65, 28)
    for nome, cor in zip(ordem, cores):
        vals = hi_err_pct[nome]
        dentro = np.mean(np.abs(vals) <= 25) * 100
        ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=2.0,
                color=cor, label=f"{nome} ({dentro:.1f}% em ±25%)")

    ax.set_xlim(-65, 65)
    ax.set_xlabel("Erro Relativo no Aporte Térmico (%)")
    ax.set_ylabel("Densidade")
    titulo = "Distribuição do Erro de Aporte Térmico (Heat Input) — Predição Conjunta (U, I, v)"
    if demo:
        titulo += " [DEMO]"
    ax.set_title(titulo)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E0")

    out = outdir / "fig6_erro_aporte_termico.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 7: Importância de Variáveis por Grupos (Grouped SHAP - Dados Reais)
# =============================================================================
def fig7_grouped_shap(outdir: Path) -> Path:
    # Valores exatos da análise Grouped SHAP no modelo_tokenizacao.onnx (n_test=175)
    grupos = [
        "Espessura e Geometria",
        "Embeddings de Material (e_b + e_f)",
        "Gás de Proteção",
        "Posição / Etapa do Passe",
        "Processo de Soldagem",
        "P-Number",
        "Limpeza",
        "Normas de Referência",
    ]
    valores = [22.79, 15.97, 15.01, 13.59, 12.93, 5.60, 2.95, 1.52]

    # Ordena crescente para barra horizontal (maior no topo)
    pares = sorted(zip(valores, grupos))
    vals_ord = [p[0] for p in pares]
    grps_ord = [p[1] for p in pares]

    cores = [
        PALETTE["ngram"] if "Embeddings" in g else (PALETTE["slate"] if "Normas" in g or "Limpeza" in g else PALETTE["onehot"])
        for g in grps_ord
    ]

    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    y = np.arange(len(grps_ord))
    bars = ax.barh(y, vals_ord, color=cores, height=0.62, edgecolor="white")

    for bar, v in zip(bars, vals_ord):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%",
                va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1A202C")

    ax.set_yticks(y)
    ax.set_yticklabels(grps_ord)
    ax.set_xlim(0, 27)
    ax.set_xlabel("Contribuição Média Relativa — Grouped SHAP (%)")
    ax.set_title("Importância Física e Semântica das Variáveis (Modelo N-gram)")

    legenda = [
        mpatches.Patch(color=PALETTE["onehot"], label="Variáveis Físicas/Operacionais"),
        mpatches.Patch(color=PALETTE["ngram"], label="Embeddings de Material (~3× P-Number)"),
        mpatches.Patch(color=PALETTE["slate"], label="Metadados / Baixo Impacto"),
    ]
    ax.legend(handles=legenda, loc="lower right", frameon=True, facecolor="white")

    out = outdir / "fig7_grouped_shap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 8: Desempenho (MAE) por Processo e Etapa do Passe
# =============================================================================
def fig8_desempenho_processo_etapa(
    outdir: Path,
    mae_processo: dict[str, dict[str, float]],
    mae_etapa: dict[str, dict[str, float]],
    demo: bool = False,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Painel A: Por Processo (TIG, ER, FCAW)
    processos = ["TIG", "ER", "FCAW"]
    modelos = ["One-Hot", "Entity Emb.", "N-gram"]
    cores = [PALETTE["onehot"], PALETTE["entity"], PALETTE["ngram"]]
    x = np.arange(len(processos))
    w = 0.25

    ax = axes[0]
    for i, (m, c) in enumerate(zip(modelos, cores)):
        vals = [mae_processo[p][m] for p in processos]
        ax.bar(x + (i - 1) * w, vals, width=w, color=c, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(processos)
    ax.set_ylabel("MAE Normalizado (ou Corrente [A])")
    ax.set_title("(a) Erro por Processo de Soldagem")
    ax.legend(frameon=True)

    # Painel B: Por Etapa do Passe (Raiz, Enchimento, Acabamento)
    etapas = ["Raiz", "Enchimento", "Acabamento"]
    x2 = np.arange(len(etapas))
    ax = axes[1]
    for i, (m, c) in enumerate(zip(modelos, cores)):
        vals = [mae_etapa[e][m] for e in etapas]
        ax.bar(x2 + (i - 1) * w, vals, width=w, color=c, label=m)
    ax.set_xticks(x2)
    ax.set_xticklabels(etapas)
    ax.set_ylabel("MAE Normalizado (ou Corrente [A])")
    ax.set_title("(b) Erro por Etapa do Passe")
    ax.legend(frameon=True)

    titulo = "Análise Segmentada por Processo e Etapa do Passe"
    if demo:
        titulo += " [DEMO - DADOS SINTÉTICOS]"
    fig.suptitle(titulo, fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = outdir / "fig8_desempenho_processo_etapa.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# GERADOR DE DADOS DEMO (APENAS PARA TESTE DE LAYOUT)
# =============================================================================
def gerar_dados_demo():
    rng = np.random.default_rng(42)

    # Fig 4: embeddings sintéticos
    emb_ent_tr = rng.normal(0, 1.0, (60, 16))
    emb_ent_unk = np.zeros((14, 16))
    emb_ng_tr = rng.normal(0, 1.0, (60, 16))
    emb_ng_oov = emb_ng_tr[:8] + rng.normal(0, 0.25, (8, 16))
    labels_oov = ["ER70S-6", "ER308L", "ER316L", "A516-Gr70", "A335-P11", "ER80S-B2"]

    # Fig 5: paridade sintética
    n = 123
    u_true = rng.uniform(11, 29, n)
    i_true = rng.uniform(90, 260, n)
    v_true = rng.uniform(110, 340, n)
    y_true = {"tensao": u_true, "corrente": i_true, "velocidade": v_true}
    y_pred = {
        "tensao": u_true + rng.normal(0, 1.8, n),
        "corrente": i_true + rng.normal(0, 16.5, n),
        "velocidade": v_true + rng.normal(0, 29.0, n),
    }

    # Fig 6: erro de heat input sintético
    hi_err_pct = {
        "One-Hot (encode)": rng.normal(2.0, 21.0, 175),
        "Entity Emb. (mappings)": rng.normal(-3.0, 23.0, 175),
        "N-gram (tokenização)": rng.normal(0.5, 16.0, 175),
    }

    # Fig 8: MAE por processo e etapa sintético
    mae_processo = {
        "TIG": {"One-Hot": 14.2, "Entity Emb.": 15.1, "N-gram": 12.8},
        "ER": {"One-Hot": 18.5, "Entity Emb.": 19.0, "N-gram": 16.2},
        "FCAW": {"One-Hot": 22.1, "Entity Emb.": 21.4, "N-gram": 18.9},
    }
    mae_etapa = {
        "Raiz": {"One-Hot": 16.8, "Entity Emb.": 17.5, "N-gram": 14.7},
        "Enchimento": {"One-Hot": 19.4, "Entity Emb.": 18.9, "N-gram": 16.9},
        "Acabamento": {"One-Hot": 17.9, "Entity Emb.": 18.2, "N-gram": 15.8},
    }

    return {
        "fig4": (emb_ent_tr, emb_ent_unk, emb_ng_tr, emb_ng_oov, labels_oov),
        "fig5": (y_true, y_pred),
        "fig6": hi_err_pct,
        "fig8": (mae_processo, mae_etapa),
    }


def main():
    parser = argparse.ArgumentParser(description="Gera visualizações 300 DPI para o artigo COBEF 2027.")
    parser.add_argument("--outdir", type=Path, default=Path("figuras_cobef"), help="Pasta de saída das figuras.")
    parser.add_argument("--demo", action="store_true", help="Gera também Figs 4, 5, 6 e 8 com dados sintéticos para testar layout.")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    configurar_estilo()

    geradas = [
        fig1_pipeline_tokenizacao(args.outdir),
        fig2_arquitetura_mtl(args.outdir),
        fig3_slope_generalizacao(args.outdir),
        fig7_grouped_shap(args.outdir),
    ]

    if args.demo:
        demo = gerar_dados_demo()
        geradas.extend([
            fig4_espaco_latente_pca(args.outdir, *demo["fig4"], demo=True),
            fig5_paridade_normativa(args.outdir, *demo["fig5"], demo=True),
            fig6_erro_aporte_termico(args.outdir, demo["fig6"], demo=True),
            fig8_desempenho_processo_etapa(args.outdsir, *demo["fig8"], demo=True),
        ])

    print("Figuras geradas com sucesso:")
    for p in geradas:
        print(f" - {p}")


if __name__ == "__main__":
    main()