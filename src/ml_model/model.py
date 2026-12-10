import torch
import torch.nn as nn


def _ativacao(nome: str) -> nn.Module:
    nome = nome.lower()
    if nome == "relu":
        return nn.ReLU()
    if nome in ("leakyrelu", "leaky_relu"):
        return nn.LeakyReLU()
    if nome == "gelu":
        return nn.GELU()
    if nome == "tanh":
        return nn.Tanh()
    if nome == "silu":
        return nn.SiLU()
    raise ValueError(f"Ativação desconhecida: {nome}")


class MaterialNgramEncoder(nn.Module):
    """Embedding de n-gramas (hashing) + média ignorando padding (pad_idx=0)."""
    def __init__(self, num_buckets: int, embed_dim: int, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(num_buckets + 1, embed_dim, padding_idx=pad_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(1)
        x = x.long()
        emb = self.embedding(x)
        mask = (x != 0).unsqueeze(-1).to(emb.dtype)
        soma = (emb * mask).sum(dim=1)
        return soma / mask.sum(dim=1).clamp(min=1)


class TroncoMTL(nn.Module):
    """
    Tronco neural e cabeças Multi-Head 100% idênticos para encode, mappings e tokenização
    (garantia ceteris paribus: 2 camadas ocultas + BatchNorm + Dropout + 3 cabeças dedicadas).
    """
    def __init__(
        self,
        in_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout_rate: float = 0.1,
        activation: str = "silu",
    ):
        super().__init__()
        camadas = []
        atual = in_dim
        for _ in range(num_layers):
            camadas.append(nn.Linear(atual, hidden_size))
            camadas.append(_ativacao(activation))
            camadas.append(nn.BatchNorm1d(hidden_size))
            camadas.append(nn.Dropout(dropout_rate))
            atual = hidden_size
        self.camadas_ocultas = nn.Sequential(*camadas)

        head_size = max(16, hidden_size // 2)
        self.head_voltagem = nn.Sequential(
            nn.Linear(hidden_size, head_size), _ativacao(activation), nn.Linear(head_size, 1)
        )
        self.head_amperagem = nn.Sequential(
            nn.Linear(hidden_size, head_size), _ativacao(activation), nn.Linear(head_size, 1)
        )
        self.head_velocidade = nn.Sequential(
            nn.Linear(hidden_size, head_size), _ativacao(activation), nn.Linear(head_size, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.camadas_ocultas(x)
        return torch.cat(
            [self.head_voltagem(h), self.head_amperagem(h), self.head_velocidade(h)],
            dim=1,
        )


class RedeSoldagemEncode(nn.Module):
    """Baseline One-Hot Encoding usando o MESMO TroncoMTL Multi-Head."""
    def __init__(
        self,
        num_features_continuas: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout_rate: float = 0.1,
        activation: str = "silu",
    ):
        super().__init__()
        self.mtl = TroncoMTL(
            in_dim=num_features_continuas,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            activation=activation,
        )

    def forward(self, x_num_cat: torch.Tensor) -> torch.Tensor:
        return self.mtl(x_num_cat)


class RedeSoldagemMappings(nn.Module):
    """Entity Embeddings clássicos com DUAS tabelas independentes (sem colisão base/adição)."""
    def __init__(
        self,
        num_features_continuas: int,
        num_classes_base: int,
        num_classes_add: int,
        emb_dim: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout_rate: float = 0.1,
        activation: str = "silu",
    ):
        super().__init__()
        self.emb_base = nn.Embedding(num_classes_base, emb_dim, padding_idx=0)
        self.emb_add = nn.Embedding(num_classes_add, emb_dim, padding_idx=0)
        self.mtl = TroncoMTL(
            in_dim=num_features_continuas + 2 * emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            activation=activation,
        )

    def forward(
        self,
        x_num_cat: torch.Tensor,
        x_material_base: torch.Tensor,
        x_material_add: torch.Tensor,
    ) -> torch.Tensor:
        e_base = self.emb_base(x_material_base.long())
        e_add = self.emb_add(x_material_add.long())
        return self.mtl(torch.cat([x_num_cat, e_base, e_add], dim=1))


class RedeSoldagemTokenizacao(nn.Module):
    """Modelo proposto com n-gram hashing (2 tabelas separadas para base e adição) + TroncoMTL."""
    def __init__(
        self,
        num_features_continuas: int,
        num_buckets: int = 512,
        emb_dim: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout_rate: float = 0.1,
        activation: str = "silu",
    ):
        super().__init__()
        self.enc_base = MaterialNgramEncoder(num_buckets=num_buckets, embed_dim=emb_dim, pad_idx=0)
        self.enc_add = MaterialNgramEncoder(num_buckets=num_buckets, embed_dim=emb_dim, pad_idx=0)
        self.mtl = TroncoMTL(
            in_dim=num_features_continuas + 2 * emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            activation=activation,
        )

    def forward(
        self,
        x_num_cat: torch.Tensor,
        x_material_base: torch.Tensor,
        x_material_add: torch.Tensor,
    ) -> torch.Tensor:
        e_base = self.enc_base(x_material_base)
        e_add = self.enc_add(x_material_add)
        return self.mtl(torch.cat([x_num_cat, e_base, e_add], dim=1))
