import re
import zlib

# Tokenização por n-gramas de caracteres com hashing trick (estilo fastText).
# Ajustado de (1, 2) / 2048 (85,5% buckets mortos) para (2, 3) / 512,
# capturando códigos metalúrgicos de 3 caracteres (304, 316, 701, 625, P11, P91).
NGRAM_SIZES = (1, 2, 3)
NUM_BUCKETS = 512
MAX_NGRAMS = 128
PAD_IDX = 0


def normalizar(material: str) -> str:
    """Maiúsculas e remove tudo que não for A-Z ou 0-9 (hífen, espaço etc.)."""
    return re.sub(r"[^A-Z0-9]", "", str(material).upper())


def char_ngrams(material: str, ns=NGRAM_SIZES) -> list[str]:
    """Gera n-gramas de caracteres com marcadores '<' e '>'."""
    s = f"<{normalizar(material)}>"
    grams = []
    for n in ns:
        if len(s) >= n:
            grams += [s[i:i + n] for i in range(len(s) - n + 1)]
    return grams


def encode(material: str) -> list[int]:
    """Converte o código do material em lista fixa de tamanho MAX_NGRAMS com ids 1..NUM_BUCKETS."""
    ids = [1 + zlib.crc32(g.encode()) % NUM_BUCKETS for g in char_ngrams(material)]
    ids = ids[:MAX_NGRAMS]
    return ids + [PAD_IDX] * (MAX_NGRAMS - len(ids))
