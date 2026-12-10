import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset, Subset


class DatasetSoldagemCV(Dataset):
    """
    Carrega EXCLUSIVAMENTE o conjunto de treino (X_train_* e y_train) para CV,
    garantindo zero vazamento de X_test durante validação cruzada e exportação ONNX.
    """
    def __init__(self, caminho_arquivo_pt: str, modo: str):
        dados = torch.load(caminho_arquivo_pt, weights_only=True)
        self.modo = modo
        self.x_num_cat = dados["X_train_num"]
        self.y = dados["y_train"]

        if modo in ("mappings", "tokenizacao"):
            assert self.x_num_cat.shape[1] == 78, (
                f"[{modo}] Esperado 78 colunas tabulares, obtido {self.x_num_cat.shape[1]}"
            )
            self.x_emb_base = dados["X_train_emb_base"]
            self.x_emb_add = dados["X_train_emb_add"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if self.modo == "encode":
            return (self.x_num_cat[idx],), self.y[idx]
        return (self.x_num_cat[idx], self.x_emb_base[idx], self.x_emb_add[idx]), self.y[idx]


def data_loader_cross_validation(
    caminho_arquivo_pt: str,
    modo: str,
    batch_size: int = 32,
    k_folds: int = 5,
    seed: int = 42,
):
    dataset = DatasetSoldagemCV(caminho_arquivo_pt, modo=modo)
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
    dataloaders_folds = []
    for train_ids, val_ids in kfold.split(dataset):
        loader_treino = DataLoader(
            Subset(dataset, train_ids), batch_size=batch_size, shuffle=True, drop_last=True
        )
        loader_val = DataLoader(
            Subset(dataset, val_ids), batch_size=batch_size, shuffle=False
        )
        dataloaders_folds.append((loader_treino, loader_val))
    return dataloaders_folds
