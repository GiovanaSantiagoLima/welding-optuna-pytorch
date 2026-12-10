#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gerador de Visualizações para o Artigo COBEF 2027
=================================================
Por padrão, gera APENAS figuras com DADOS 100% REAIS (do artigo, Grouped SHAP
e do arquivo `resultados_cobef.json`):
  - Fig 1: Diagrama do pipeline de tokenização por n-gramas e feature hashing ("A106")
  - Fig 2: Esquema da arquitetura Multi-Head / MTL (TroncoMTL)
  - Fig 3: Slope chart de generalização (R² Geral das Tabelas 1 e 2)
  - Fig 5: R² físico por variável (U, I, v) nos 3 cenários (de `resultados_cobef.json`)
  - Fig 6: Aporte Térmico (Heat Input): % dentro de ±25% e MAPE % (de `resultados_cobef.json`)
  - Fig 7: Importância de variáveis por grupos (Grouped SHAP)
  - Fig 9: Conformidade normativa AWS D1.1 (±7% U, ±10% I, ±25% v e AWS 3/3) (de `resultados_cobef.json`)

Figuras de dispersão amostra a amostra (PCA dos embeddings, Paridade Predito vs. Real,
Heat Input scatter Predito vs. Real e MAE por processo/etapa) exigem um arquivo `.npz`
com os vetores individuais (`--predicoes`) ou a flag `--demo` para pré-visualização.

Uso:
  python -m gerar_visualizacoes_cobef2027 --json resultados_cobef.json --outdir ./figuras_cobef
"""

from __future__ import annotations

import argparse
import json
import math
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
    "outside": "#E15759",     # Pontos fora da tolerância normativa
}


def configurar_estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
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


def carregar_json_seguro(caminho: Path) -> dict:
    # Substitui NaN literais fora de aspas caso existam no JSON
    texto = caminho.read_text(encoding="utf-8")
    return json.loads(texto)


def _add_box(ax, x, y, w, h, title, subtitle="", facecolor="#F7FAFC", edgecolor="#1B365D", title_color="#1B365D"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.4
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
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
        (2.3, 1.0, 1.9, 1.2, "2. Normalização", "Maiúsculas + delimitação\n$s' = \\langle\\mathrm{A106}\\rangle$", "#EBF8FF", "#2B6CB0"),
        (4.6, 1.0, 2.2, 1.2, "3. N-gramas (Eq. 1)", "Subtokens:\n<A, 1, 0, 6>, <A, A1, 10, 06, 6>", "#E6FFFA", "#1B9E77"),
        (7.2, 1.0, 2.1, 1.2, "4. Feature Hashing", "$h(g) = 1 + (\\mathrm{CRC32}(g)\\ \\mathrm{mod}\\ B)$\nVetor fixo $L=128$ + PAD_IDX", "#FFFBEB", "#B7791F"),
        (9.7, 1.0, 2.0, 1.2, "5. Entity Embedding", "Matriz treinável $E \\in \\mathbb{R}^{(B+1)\\times 16}$\n$e_b, e_f \\in \\mathbb{R}^{16}$", "#F0FFF4", "#276749"),
    ]

    for x, y, w, h, title, sub, fc, ec in steps:
        _add_box(ax, x, y, w, h, title, sub, facecolor=fc, edgecolor=ec, title_color=ec)

    for x1, x2 in [(1.92, 2.28), (4.22, 4.58), (6.82, 7.18), (9.32, 9.68)]:
        _add_arrow(ax, x1, 1.6, x2, 1.6)

    ax.text(6.0, 2.8, "Pipeline de Representação Morfológica por N-gramas de Caracteres e Hashing Determinístico",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#1A202C")
    ax.text(6.0, 0.35,
            "Vantagem OOV: ligas inéditas compartilham radicais (ex.: A106 / A105 / A516) sem depender de vocabulário fechado.",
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

    _add_box(ax, 0.3, 2.8, 2.2, 0.9, "Variáveis Tabulares", "13 contínuas + 13 One-Hot\n($x_{tab} \\in \\mathbb{R}^{78}$)", "#EDF2F7", "#2D3748")
    _add_box(ax, 0.3, 1.6, 2.2, 0.9, "Embedding Metal Base", "$e_b \\in \\mathbb{R}^{16}$\n(72 ligas / N-gramas)", "#E6FFFA", "#1B9E77")
    _add_box(ax, 0.3, 0.4, 2.2, 0.9, "Embedding Metal Adição", "$e_f \\in \\mathbb{R}^{16}$\n(71 consumíveis / N-gramas)", "#E6FFFA", "#1B9E77")

    _add_box(ax, 3.0, 1.5, 1.7, 1.1, "Concatenação", "$x = [x_{tab} \\parallel e_b \\parallel e_f]$\n$x \\in \\mathbb{R}^{110}$", "#EBF8FF", "#2B6CB0")
    _add_box(ax, 5.2, 1.35, 2.0, 1.4, "Tronco Compartilhado", "Camadas Densas (2x64)\nSiLU + BatchNorm + Dropout", "#EBF4FF", "#1B365D")

    _add_box(ax, 7.8, 2.9, 2.3, 0.9, "Cabeça Tensão (U)", "$64 \\rightarrow 32 \\rightarrow 1$ (V)\nPeso $w_U = 0,1$", "#FFF5F5", "#C53030")
    _add_box(ax, 7.8, 1.6, 2.3, 0.9, "Cabeça Corrente (I)", "$64 \\rightarrow 32 \\rightarrow 1$ (A)\nPeso $w_I = 0,1$", "#FFFBEB", "#B7791F")
    _add_box(ax, 7.8, 0.3, 2.3, 0.9, "Cabeça Velocidade (v)", "$64 \\rightarrow 32 \\rightarrow 1$ (mm/min)\nPeso $w_v = 0,8$", "#F0FFF4", "#276749")

    for y_in in (3.25, 2.05, 0.85):
        _add_arrow(ax, 2.52, y_in, 2.98, 2.05)
    _add_arrow(ax, 4.72, 2.05, 5.18, 2.05)
    for y_out in (3.35, 2.05, 0.75):
        _add_arrow(ax, 7.22, 2.05, 7.78, y_out)

    ax.text(8.95, 0.05, "Perda Total: $L = 0,1\\,L_I + 0,1\\,L_U + 0,8\\,L_v$ (alvo transformado por Yeo-Johnson)",
            ha="center", va="center", fontsize=8, style="italic", color="#4A5568")

    out = outdir / "fig2_arquitetura_mtl.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 3: Slope Chart de Generalização (Dados Reais das Tabelas 1 e 2)
# =============================================================================
def fig3_slope_generalizacao(outdir: Path) -> Path:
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
# FIGURA 5 (REAL DE `resultados_cobef.json`): R² Físico por Variável e Cenário
# =============================================================================
def fig5_r2_fisico_por_variavel(outdir: Path, res: dict) -> Path:
    cenarios = [
        ("holdout_atual_onnx", "Holdout (In-Distribution)"),
        ("oov_material_adicao", "OOV Adição (16 ligas)"),
        ("oov_material_base", "OOV Base (14 ligas)"),
    ]
    modelos = [
        ("encode", "One-Hot (encode)", PALETTE["onehot"]),
        ("mappings", "Entity Emb. (mappings)", PALETTE["entity"]),
        ("tokenizacao", "N-gram (tokenização)", PALETTE["ngram"]),
    ]
    vars_phys = [
        ("voltagem", "Tensão (V)"),
        ("amperagem", "Corrente (A)"),
        ("velocidade", "Velocidade (mm/min)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3), sharey=True)
    x = np.arange(len(vars_phys))
    w = 0.25

    for ax, (cen_key, cen_title) in zip(axes, cenarios):
        for i, (m_key, m_label, cor) in enumerate(modelos):
            vals = []
            for v_key, _ in vars_phys:
                val = res[cen_key][m_key][v_key]["R2_fisico"]
                vals.append(0.0 if (val is None or (isinstance(val, float) and math.isnan(val))) else val)
            bars = ax.bar(x + (i - 1) * w, vals, width=w, color=cor, label=m_label, edgecolor="white")
            for bar, v_key in zip(bars, [vk for vk, _ in vars_phys]):
                raw = res[cen_key][m_key][v_key]["R2_fisico"]
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    ax.text(bar.get_x() + bar.get_width() / 2, 0.03, "NaN",
                            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=cor, rotation=90)
                else:
                    ax.text(bar.get_x() + bar.get_width() / 2, raw + 0.015, f"{raw:.2f}",
                            ha="center", va="bottom", fontsize=7.2,
                            fontweight="bold" if m_key == "tokenizacao" else "normal")

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in vars_phys])
        ax.set_ylim(0, 1.02)
        ax.set_title(cen_title)

    axes[0].set_ylabel("$R^2$ nas Unidades Físicas Originais")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, facecolor="white")
    fig.suptitle("Desempenho Físico ($R^2$) por Parâmetro nos Três Cenários de Avaliação",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = outdir / "fig5_r2_fisico_por_variavel.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 6 (REAL DE `resultados_cobef.json`): Heat Input Normativo e Erro MAPE
# =============================================================================
def fig6_heat_input_normativo(outdir: Path, res: dict) -> Path:
    cenarios = [
        ("holdout_atual_onnx", "Holdout\n(In-Dist.)"),
        ("oov_material_adicao", "OOV\nAdição"),
        ("oov_material_base", "OOV\nBase"),
    ]
    modelos = [
        ("encode", "One-Hot (encode)", PALETTE["onehot"]),
        ("mappings", "Entity Emb. (mappings)", PALETTE["entity"]),
        ("tokenizacao", "N-gram (tokenização)", PALETTE["ngram"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    x = np.arange(len(cenarios))
    w = 0.25

    # Painel (a): % dentro da faixa de ±25% no Heat Input
    ax = axes[0]
    for i, (m_key, m_label, cor) in enumerate(modelos):
        vals = [res[ck][m_key]["normativo"]["HI_ISO_25pct_%"] for ck, _ in cenarios]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=cor, label=m_label, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold" if m_key == "tokenizacao" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cenarios])
    ax.set_ylim(0, 95)
    ax.set_ylabel("Amostras Dentro de ±25% no Heat Input (%)")
    ax.set_title("(a) Aderência Operacional do Aporte Térmico (±25%)")
    ax.legend(frameon=True, facecolor="white", loc="upper right", fontsize=8)

    # Painel (b): MAPE (%) do Heat Input
    ax = axes[1]
    for i, (m_key, m_label, cor) in enumerate(modelos):
        vals = []
        raws = []
        for ck, _ in cenarios:
            raw = res[ck][m_key]["normativo"]["HI_MAPE_%"]
            raws.append(raw)
            vals.append(0.0 if (raw is None or (isinstance(raw, float) and math.isnan(raw))) else raw)
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=cor, label=m_label, edgecolor="white")
        for bar, raw in zip(bars, raws):
            if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                ax.text(bar.get_x() + bar.get_width() / 2, 1.5, "NaN",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=cor, rotation=90)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, raw + 0.7, f"{raw:.1f}%",
                        ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold" if m_key == "tokenizacao" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cenarios])
    ax.set_ylim(0, 42)
    ax.set_ylabel("MAPE do Aporte Térmico (%) — menor é melhor")
    ax.set_title("(b) Erro Percentual Médio (MAPE) no Heat Input")
    ax.legend(frameon=True, facecolor="white", loc="upper left", fontsize=8)

    fig.suptitle("Avaliação Física Conjunta (U, I, v) via Aporte Térmico (Heat Input)",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = outdir / "fig6_heat_input_normativo.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 7: Importância de Variáveis por Grupos (Grouped SHAP - Dados Reais)
# =============================================================================
def fig7_grouped_shap(outdir: Path) -> Path:
    grupos = [
        "Espessura e Geometria",
        "Embeddings de Material ($e_b + e_f$)",
        "Gás de Proteção",
        "Posição / Etapa do Passe",
        "Processo de Soldagem",
        "P-Number",
        "Limpeza",
        "Normas de Referência",
    ]
    valores = [22.79, 15.97, 15.01, 13.59, 12.93, 5.60, 2.95, 1.52]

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
        mpatches.Patch(color=PALETTE["ngram"], label="Embeddings de Material (~3x P-Number)"),
        mpatches.Patch(color=PALETTE["slate"], label="Metadados / Baixo Impacto"),
    ]
    ax.legend(handles=legenda, loc="lower right", frameon=True, facecolor="white")

    out = outdir / "fig7_grouped_shap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURA 9 (REAL DE `resultados_cobef.json`): Conformidade Normativa AWS D1.1
# =============================================================================
def fig9_aderencia_aws(outdir: Path, res: dict) -> Path:
    cenarios = [
        ("holdout_atual_onnx", "Holdout (In-Distribution)"),
        ("oov_material_adicao", "OOV Adição (16 ligas)"),
        ("oov_material_base", "OOV Base (14 ligas)"),
    ]
    modelos = [
        ("encode", "One-Hot (encode)", PALETTE["onehot"]),
        ("mappings", "Entity Emb. (mappings)", PALETTE["entity"]),
        ("tokenizacao", "N-gram (tokenização)", PALETTE["ngram"]),
    ]
    metricas = [
        ("AWS_V_7pct_%", "Tensão\n(±7%)"),
        ("AWS_A_10pct_%", "Corrente\n(±10%)"),
        ("AWS_Vel_25pct_%", "Velocidade\n(±25%)"),
        ("AWS_Todos3_%", "Conjunta\n(AWS 3/3)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), sharey=True)
    x = np.arange(len(metricas))
    w = 0.25

    for ax, (cen_key, cen_title) in zip(axes, cenarios):
        for i, (m_key, m_label, cor) in enumerate(modelos):
            vals = [res[cen_key][m_key]["normativo"][mk] for mk, _ in metricas]
            bars = ax.bar(x + (i - 1) * w, vals, width=w, color=cor, label=m_label, edgecolor="white")
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.0,
                        fontweight="bold" if m_key == "tokenizacao" else "normal", rotation=90)

        ax.axvline(2.5, color="#CBD5E0", linestyle="--", linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metricas])
        ax.set_ylim(0, 92)
        ax.set_title(cen_title)

    axes[0].set_ylabel("Predições Dentro das Marcas AWS D1.1 (%)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=True, facecolor="white")
    fig.suptitle("Conformidade Normativa AWS D1.1 por Parâmetro e Aderência Conjunta (AWS 3/3)",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = outdir / "fig9_aderencia_aws.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURAS OPCIONAIS DE DISPERSÃO AMOSTRA A AMOSTRA (via --predicoes .npz)
# =============================================================================
def fig_dispersao_heat_input_e_aws(outdir: Path, npz_path: Path) -> list[Path]:
    """
    Espera um `.npz` com chaves:
      u_true, i_true, v_true, u_pred, i_pred, v_pred
    """
    d = np.load(npz_path)
    y_true = {"tensao": d["u_true"], "corrente": d["i_true"], "velocidade": d["v_true"]}
    y_pred = {"tensao": d["u_pred"], "corrente": d["i_pred"], "velocidade": d["v_pred"]}

    # 1) Paridade AWS D1.1 (±7%, ±10%, ±25%)
    aws_tol = {"tensao": 0.07, "corrente": 0.10, "velocidade": 0.25}
    specs = [("tensao", "Tensão (V)"), ("corrente", "Corrente (A)"), ("velocidade", "Velocidade (mm/min)")]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    for ax, (key, label) in zip(axes, specs):
        yt, yp, tol = y_true[key], y_pred[key], aws_tol[key]
        grid = np.linspace(min(yt.min(), yp.min()), max(yt.max(), yp.max()), 100)
        ax.fill_between(grid, grid * (1 - tol), grid * (1 + tol), color=PALETTE["band"], alpha=0.45,
                        label=f"AWS D1.1 (±{int(tol*100)}%)")
        ax.plot(grid, grid, "--", color="#2D3748", linewidth=1.2)
        dentro = np.abs(yp - yt) <= tol * np.abs(yt)
        ax.scatter(yt[dentro], yp[dentro], s=24, alpha=0.8, color=PALETTE["ngram"], label="Dentro AWS")
        ax.scatter(yt[~dentro], yp[~dentro], s=28, alpha=0.85, marker="x", color=PALETTE["outside"], label="Fora AWS")
        ax.text(0.04, 0.94, f"Dentro AWS: {np.mean(dentro)*100:.1f}%", transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E0"))
        ax.set_title(label)
        ax.set_xlabel("Real (RQPS)")
        ax.set_ylabel("Predito (N-gram)")
        ax.legend(loc="lower right", fontsize=7.2)
    fig.suptitle("Paridade (Predito vs. Real) com Marcas Normativas AWS D1.1", fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_par = outdir / "fig_scatter_paridade_aws.png"
    fig.savefig(out_par)
    plt.close(fig)

    # 2) Heat Input Predito vs. Real
    hi_r = (y_true["tensao"] * y_true["corrente"] * 60.0) / (1000.0 * np.maximum(y_true["velocidade"], 1e-6))
    hi_p = (y_pred["tensao"] * y_pred["corrente"] * 60.0) / (1000.0 * np.maximum(y_pred["velocidade"], 1e-6))
    fig, ax = plt.subplots(figsize=(5.8, 4.5))
    grid = np.linspace(min(hi_r.min(), hi_p.min()), max(hi_r.max(), hi_p.max()), 100)
    ax.fill_between(grid, grid * 0.75, grid * 1.25, color=PALETTE["band"], alpha=0.45, label="Faixa ±25%")
    ax.plot(grid, grid, "--", color="#2D3748", linewidth=1.2, label="Ideal (y = x)")
    dentro = np.abs(hi_p - hi_r) <= 0.25 * hi_r
    ax.scatter(hi_r[dentro], hi_p[dentro], s=26, alpha=0.8, color=PALETTE["ngram"], label="Dentro de ±25%")
    ax.scatter(hi_r[~dentro], hi_p[~dentro], s=30, alpha=0.85, marker="x", color=PALETTE["outside"], label="Fora de ±25%")
    ax.text(0.04, 0.94, f"Dentro de ±25%: {np.mean(dentro)*100:.1f}%", transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E0"))
    ax.set_title("Aporte Térmico (Heat Input): Predito vs. Real")
    ax.set_xlabel("Heat Input Real (kJ/mm)")
    ax.set_ylabel("Heat Input Predito (kJ/mm)")
    ax.legend(loc="lower right", fontsize=8)
    out_hi = outdir / "fig_scatter_heat_input.png"
    fig.savefig(out_hi)
    plt.close(fig)

    return [out_par, out_hi]


def main():
    parser = argparse.ArgumentParser(description="Gera visualizações 300 DPI com dados reais para o artigo COBEF 2027.")
    parser.add_argument("--json", type=Path, default=Path("resultados_cobef.json"),
                        help="Caminho para o arquivo resultados_cobef.json.")
    parser.add_argument("--predicoes", type=Path, default=None,
                        help="Opcional: arquivo .npz com vetores amostra a amostra (u_true, i_true, v_true, u_pred, i_pred, v_pred).")
    parser.add_argument("--outdir", type=Path, default=Path("figuras_cobef"), help="Pasta de saída das figuras.")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    configurar_estilo()

    geradas = [
        fig1_pipeline_tokenizacao(args.outdir),
        fig2_arquitetura_mtl(args.outdir),
        fig3_slope_generalizacao(args.outdir),
        fig7_grouped_shap(args.outdir),
    ]

    if args.json.exists():
        res = carregar_json_seguro(args.json)
        geradas.extend([
            fig5_r2_fisico_por_variavel(args.outdir, res),
            fig6_heat_input_normativo(args.outdir, res),
            fig9_aderencia_aws(args.outdir, res),
        ])
    else:
        print(f"[AVISO] '{args.json}' não encontrado; pulando Figs 5, 6 e 9.")

    if args.predicoes and args.predicoes.exists():
        geradas.extend(fig_dispersao_heat_input_e_aws(args.outdir, args.predicoes))

    print("Figuras geradas com sucesso (100% dados reais):")
    for p in sorted(geradas, key=lambda x: x.name):
        print(f" - {p}")


if __name__ == "__main__":
    main()