import re
import pandas as pd

def normalizar_liga(texto: str) -> str:
    # Remove espaços, hífens, barras e padroniza em minúsculas
    return re.sub(r'[\s\-_/\.]+', '', str(texto).strip().lower())

def auditar_oov(df_treino: pd.DataFrame, df_oov: pd.DataFrame, coluna: str):
    treino_exato = set(df_treino[coluna].dropna().unique())
    oov_exato = set(df_oov[coluna].dropna().unique())
    
    vazamento_exato = treino_exato & oov_exato
    
    treino_norm = {normalizar_liga(x): x for x in treino_exato}
    oov_norm = {normalizar_liga(x): x for x in oov_exato}
    
    chaves_vazadas = set(treino_norm.keys()) & set(oov_norm.keys())
    vazamento_grafia = [(treino_norm[k], oov_norm[k]) for k in chaves_vazadas]
    
    print(f"=== Auditoria OOV: {coluna} ===")
    print(f"Ligas únicas no treino: {len(treino_exato)} | no OOV: {len(oov_exato)}")
    print(f"Vazamento exato: {len(vazamento_exato)} -> {vazamento_exato}")
    print(f"Vazamento por grafia diferente: {len(vazamento_grafia)} -> {vazamento_grafia}\n")

# Exemplo de uso para os dois cenários OOV:
# auditar_oov(df_treino_base, df_teste_oov_base, "material_base")
# auditar_oov(df_treino_adicao, df_teste_oov_adicao, "material_adicao")