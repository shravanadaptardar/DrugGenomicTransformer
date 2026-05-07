import os, glob, re, warnings, time, math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════════════════
# § 1  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
class Config:
    # ── paths  (all 5 files must be in DATA_DIR) ───────────────────────────
    DATA_DIR   = "./data"
    OUTPUT_DIR = "./outputs"

    # ── gene expression ────────────────────────────────────────────────────
    TOP_GENES  = 1024          # most variable genes retained

    # ── somatic mutations ──────────────────────────────────────────────────
    TOP_MUT_GENES = 512        # most frequently mutated genes retained
    # Functional mutation classes kept (all others treated as wildtype)
    FUNCTIONAL_MUT_CLASSES = {
        "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del",
        "Frame_Shift_Ins", "Splice_Site", "Splice_Region",
        "In_Frame_Del", "In_Frame_Ins", "Stop_Gained",
        "Translation_Start_Site", "Nonstop_Mutation",
    }

    # ── SMILES chemical-aware tokeniser ────────────────────────────────────
    SMILES_MAX_LEN = 128       # truncate/pad to this length

    # ── Drug Transformer encoder ───────────────────────────────────────────
    DRUG_D_MODEL  = 128        # hidden dim
    DRUG_N_HEADS  = 4          # attention heads
    DRUG_N_LAYERS = 4          # Pre-LN transformer layers
    DRUG_DIM_FF   = 256        # feed-forward expansion

    # ── Expression Residual MLP encoder ───────────────────────────────────
    EXPR_HIDDEN   = [512, 512] # hidden layers (input=1024, output=256)
    EXPR_OUT      = 256

    # ── Mutation Residual MLP encoder ─────────────────────────────────────
    MUT_HIDDEN    = [256]      # hidden layers (input=512, output=256)
    MUT_OUT       = 256

    # ── Fusion dimensions ─────────────────────────────────────────────────
    # concat[drug_cls(128)|genomic(256)|cross_drug(128)|cross_genomic(128)]
    FUSION_DIM    = 128 + 256 + 128 + 128   # = 640
    FUSION_HIDDEN = [320, 160]

    # ── training ───────────────────────────────────────────────────────────
    BATCH_SIZE    = 256
    EPOCHS        = 150
    LR            = 3e-4
    WEIGHT_DECAY  = 1e-4
    PATIENCE      = 20
    CLIP_GRAD     = 1.0
    DROPOUT       = 0.10

    # ── AMP (automatic mixed precision) ───────────────────────────────────
    USE_AMP       = torch.cuda.is_available()

    # ── splits ─────────────────────────────────────────────────────────────
    TEST_FRAC     = 0.15
    VAL_FRAC      = 0.15
    SEED          = 42

    # ── cancer lineage column ──────────────────────────────────────────────
    LINEAGE_COL   = "OncotreeLineage"

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


cfg = Config()
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
torch.manual_seed(cfg.SEED);  np.random.seed(cfg.SEED)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark        = True
    torch.cuda.manual_seed_all(cfg.SEED)
print(f"[CONFIG] Device  : {cfg.DEVICE}")
print(f"[CONFIG] AMP     : {cfg.USE_AMP}")
print(f"[CONFIG] Output  : {cfg.OUTPUT_DIR}\n")


# ══════════════════════════════════════════════════════════════════════════════
# § 2  CHEMICAL-AWARE SMILES TOKENISER
# ══════════════════════════════════════════════════════════════════════════════
class ChemSMILESTokenizer:
    """
    Regex-based chemical tokeniser that treats multi-character atoms
    (Br, Cl, Si, Se, [NH2+], [nH], etc.) as single atomic tokens.

    Vocabulary:  PAD=0  CLS=1  UNK=2  then all unique tokens from training set.
    """
    PAD, CLS, UNK = 0, 1, 2
    # Pattern: bracket atoms first, then 2-char atoms, then single chars
    _PATTERN = re.compile(
        r"(\[[^\[\]]+\]"        # bracket atoms: [NH2+], [nH], [C@@H], etc.
        r"|Br|Cl|Si|Se|@@|@"   # multi-char atoms and stereo
        r"|[A-Za-z]"           # single-letter atoms
        r"|[0-9]"              # ring closure digits
        r"|[=\#\-\+\/\\\.()]"  # bond types and branches
        r"|%[0-9]{2})"         # two-digit ring closures
    )

    def __init__(self, smiles_list: List[str], max_len: int = 128):
        self.max_len = max_len
        # Build vocabulary from all tokens found in training SMILES
        all_tokens: set = set()
        for s in smiles_list:
            all_tokens.update(self._PATTERN.findall(s))
        self.tok2id = {t: i + 3 for i, t in enumerate(sorted(all_tokens))}
        self.vocab_size = len(self.tok2id) + 3
        print(f"[SMILES] Chemical-aware vocab={self.vocab_size}  max_len={max_len}")

    def encode(self, smiles: str) -> np.ndarray:
        tokens = self._PATTERN.findall(smiles)
        ids    = [self.CLS] + [self.tok2id.get(t, self.UNK)
                                for t in tokens[:self.max_len - 1]]
        ids   += [self.PAD] * (self.max_len - len(ids))
        return np.array(ids[:self.max_len], dtype=np.int64)


# ══════════════════════════════════════════════════════════════════════════════
# § 3  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
def _find(directory: str, pattern: str) -> str:
    hits = glob.glob(os.path.join(directory, pattern))
    if not hits:
        raise FileNotFoundError(
            f"Pattern '{pattern}' not found in {directory}.\n"
            f"Files present: {os.listdir(directory)}")
    return sorted(hits)[0]


def load_expression(data_dir: str) -> pd.DataFrame:
    path = _find(data_dir, "OmicsExpression*.csv")
    print(f"[LOAD] Expression   : {os.path.basename(path)}", flush=True)
    raw = pd.read_csv(path, low_memory=False)
    id_col = None
    for col in raw.columns:
        if raw[col].dropna().astype(str).str.startswith("ACH-").mean() > 0.5:
            id_col = col; break
    if id_col is None:
        id_col = next((c for c in raw.columns if "modelid" in c.lower()), raw.columns[1])
    meta_kw = {"sequencenum","modelid","isdefault","condition","unnamed"}
    gene_cols = [c for c in raw.columns
                 if c != id_col and not any(kw in c.lower() for kw in meta_kw)]
    df = raw.set_index(id_col)[gene_cols].apply(pd.to_numeric, errors='coerce')
    print(f"          shape    : {df.shape}")
    return df


def load_model_meta(data_dir: str) -> pd.DataFrame:
    path = _find(data_dir, "Model.csv")
    print(f"[LOAD] Model meta   : {os.path.basename(path)}")
    df = pd.read_csv(path, low_memory=False)
    name_col = next((c for c in ["StrippedCellLineName","CellLineName"]
                     if c in df.columns), df.columns[2])
    df["_CLN"]    = df[name_col].str.upper().str.replace(r"[^A-Z0-9]","",regex=True)
    df["ModelID"] = df["ModelID"].astype(str)
    return df


def load_gdsc(data_dir: str) -> pd.DataFrame:
    candidates = [f for f in glob.glob(os.path.join(data_dir, "GDSC*.csv"))
                  if "Drug" not in os.path.basename(f)
                  and "Annot" not in os.path.basename(f)]
    path = candidates[0] if candidates else _find(data_dir, "GDSC*.csv")
    print(f"[LOAD] GDSC sens.   : {os.path.basename(path)}", flush=True)
    df = pd.read_csv(path, low_memory=False)
    df["_CLN"] = df["CELL_LINE_NAME"].str.upper().str.replace(r"[^A-Z0-9]","",regex=True)
    print(f"          shape    : {df.shape}")
    return df


def load_drug_annot(data_dir: str) -> pd.DataFrame:
    path = _find(data_dir, "GDSC_DrugAnnotation.csv")
    print(f"[LOAD] Drug annot.  : {os.path.basename(path)}")
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.str.strip()
    df["_DRUG"] = df.index.str.upper().str.replace(r"[^A-Z0-9]","",regex=True)
    return df


def load_mutations(data_dir: str) -> pd.DataFrame:
    """Robust MAF loader — handles duplicate columns and varied separators."""
    for pattern in ["OmicsSomaticMutations*.maf","OmicsSomatic*.maf",
                    "*.maf","OmicsSomatic*.csv"]:
        hits = glob.glob(os.path.join(data_dir, pattern))
        if hits: path = sorted(hits)[0]; break
    else:
        print("[WARN] MAF file not found — mutation encoder uses zeros")
        return pd.DataFrame(columns=["ModelID","Hugo_Symbol","Variant_Classification"])

    print(f"[LOAD] Mutations    : {os.path.basename(path)} … ", end="", flush=True)
    with open(path,"r",encoding="utf-8",errors="replace") as fh:
        for line in fh:
            if not line.startswith("#"):
                header_line = line; break
    sep = "\t" if "\t" in header_line else r"\s+"
    raw_cols = [c.strip() for c in
                (header_line.split("\t") if sep=="\t" else header_line.split())]

    ID_CANDS  = ["ModelID","DepMap_ID","Tumor_Sample_Barcode","depmap_id"]
    GN_CANDS  = ["Hugo_Symbol","Gene","hugo_symbol"]
    VC_CANDS  = ["Variant_Classification","variant_classification","Consequence"]

    def pick(cols, cands):
        cl = {c.lower():c for c in cols}
        for c in cands:
            if c.lower() in cl: return cl[c.lower()]
        return None

    col_id  = pick(raw_cols, ID_CANDS)
    col_gn  = pick(raw_cols, GN_CANDS)
    col_vc  = pick(raw_cols, VC_CANDS)

    if not all([col_id, col_gn, col_vc]):
        print(f"\n[WARN] MAF columns not identified → zeroing mutation stream")
        return pd.DataFrame(columns=["ModelID","Hugo_Symbol","Variant_Classification"])

    maf = pd.read_csv(path, sep=sep, low_memory=False, engine="python",
                      usecols=[col_id, col_gn, col_vc], comment="#")
    maf = maf.loc[:, ~maf.columns.duplicated(keep="first")]
    maf = maf.rename(columns={col_id:"ModelID",col_gn:"Hugo_Symbol",
                                col_vc:"Variant_Classification"})
    maf = maf[["ModelID","Hugo_Symbol","Variant_Classification"]].dropna()
    maf["ModelID"]   = maf["ModelID"].astype(str).str.strip()
    maf["Hugo_Symbol"]= maf["Hugo_Symbol"].astype(str).str.strip()
    maf["Variant_Classification"] = maf["Variant_Classification"].astype(str).str.strip()
    print(f"shape {maf.shape}  ({maf['ModelID'].nunique():,} lines, "
          f"{maf['Hugo_Symbol'].nunique():,} genes)")
    return maf.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# § 4  DATA MERGE
# ══════════════════════════════════════════════════════════════════════════════
def merge_all(expr, model_meta, gdsc, drug_annot, maf):
    mid_col     = "ModelID"
    lineage_col = cfg.LINEAGE_COL if cfg.LINEAGE_COL in model_meta.columns else None
    keep_meta   = [mid_col, "_CLN"] + ([lineage_col] if lineage_col else [])
    gm = gdsc.merge(model_meta[keep_meta], on="_CLN", how="inner")
    print(f"\n[MERGE] GDSC×Model           : {len(gm):>8,} rows  "
          f"({gm[mid_col].nunique():,} cell lines)")
    common   = list(set(gm[mid_col]) & set(expr.index))
    gm       = gm[gm[mid_col].isin(common)].copy()
    expr_sub = expr.loc[common]
    print(f"[MERGE] + Expression          : {len(gm):>8,} rows  "
          f"({len(common):,} cell lines, {expr_sub.shape[1]:,} genes)")
    if not maf.empty:
        ov = len(set(common) & set(maf["ModelID"]))
        print(f"[MERGE] + Mutation coverage   : {ov:,}/{len(common):,} cell lines")
    gm["_DRUG"] = (gm["DRUG_NAME"].str.upper()
                                  .str.replace(r"[^A-Z0-9]","",regex=True))
    da = drug_annot.reset_index().rename(columns={"index":"_DRUG_NAME_ORIG"})
    merged = gm.merge(da[["_DRUG","CanonicalSMILES"]], on="_DRUG", how="inner")
    merged = merged.dropna(subset=["LN_IC50","AUC","CanonicalSMILES"])
    print(f"[MERGE] + SMILES              : {len(merged):>8,} rows  "
          f"({merged['_DRUG'].nunique():,} drugs)\n")
    merged["_MODEL_ID"] = merged[mid_col]
    return merged, expr_sub


# ══════════════════════════════════════════════════════════════════════════════
# § 5  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
def top_variable_genes(expr: pd.DataFrame, n: int) -> List[str]:
    return expr.var(axis=0).dropna().nlargest(n).index.tolist()


def build_expr_dict(expr, gene_list, scaler=None, fit=True):
    X = expr[gene_list].fillna(expr[gene_list].mean())
    scaler = scaler or StandardScaler()
    Xnp = scaler.fit_transform(X.values) if fit else scaler.transform(X.values)
    return {mid: Xnp[i].astype(np.float32) for i, mid in enumerate(X.index)}, scaler


def build_mutation_binary(maf: pd.DataFrame,
                          cell_ids: List[str],
                          top_genes: Optional[List[str]] = None,
                          top_n: int = 512,
                          functional_classes: Optional[set] = None
                          ) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """
    Build binary functional mutation matrix.
    Returns {model_id → np.ndarray(top_n,) float32} and gene_list.
    """
    if functional_classes is None:
        functional_classes = cfg.FUNCTIONAL_MUT_CLASSES

    if maf.empty:
        genes = top_genes or [f"G{i}" for i in range(top_n)]
        zero  = np.zeros(len(genes), dtype=np.float32)
        return {c: zero.copy() for c in cell_ids}, genes

    # Keep only functional mutations
    func_maf = maf[maf["Variant_Classification"].isin(functional_classes)].copy()

    if top_genes is None:
        top_genes = (func_maf["Hugo_Symbol"].value_counts()
                                            .head(top_n).index.tolist())

    gene_idx = {g: i for i, g in enumerate(top_genes)}
    mut_dict = {c: np.zeros(len(top_genes), dtype=np.float32) for c in cell_ids}

    print("[FEAT] Building binary mutation matrix … ", end="", flush=True)
    for _, row in func_maf.iterrows():
        cid  = row["ModelID"]
        gene = row["Hugo_Symbol"]
        if cid in mut_dict and gene in gene_idx:
            mut_dict[cid][gene_idx[gene]] = 1.0
    print(f"done  ({len(top_genes)} genes × {len(cell_ids)} cell lines)")
    return mut_dict, top_genes


# ══════════════════════════════════════════════════════════════════════════════
# § 6  DATASET
# ══════════════════════════════════════════════════════════════════════════════
class DGTDataset(Dataset):
    """
    Each sample: (smiles_ids, expr_vec, mut_vec, ln_ic50, auc)
    """
    def __init__(self, rows, expr_dict, mut_dict, tokenizer, lineage_enc=None):
        self.rows     = rows.reset_index(drop=True)
        self.expr     = expr_dict
        self.mut      = mut_dict
        self.tok      = tokenizer
        self.le       = lineage_enc
        self.zero_mut = np.zeros(cfg.TOP_MUT_GENES, dtype=np.float32)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r   = self.rows.iloc[i]
        mid = r["_MODEL_ID"]
        return (
            torch.from_numpy(self.tok.encode(r["CanonicalSMILES"])),
            torch.from_numpy(self.expr[mid]),
            torch.from_numpy(self.mut.get(mid, self.zero_mut)),
            torch.tensor(r["LN_IC50"], dtype=torch.float32),
            torch.tensor(r["AUC"],     dtype=torch.float32),
        )


# ══════════════════════════════════════════════════════════════════════════════
# § 7  MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

# ─── A. Residual MLP block ───────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    """Linear → LayerNorm → GELU → Dropout → Linear → + skip."""
    def __init__(self, in_dim, out_dim, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.act  = nn.GELU()

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


# ─── B. Drug Transformer Encoder ─────────────────────────────────────────────
class DrugTransformerEncoder(nn.Module):
    """
    4-layer Pre-LN Transformer for SMILES.
    Returns: drug_cls (B, D) and drug_seq (B, L, D).
    """
    def __init__(self, vocab_size, d_model, n_heads, n_layers,
                 dim_ff, max_len, dropout):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pe   = nn.Embedding(max_len, d_model)   # learnable PE
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)  # Pre-LN
        self.enc  = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                          enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens):
        pad_mask = (tokens == 0)                       # (B, L)
        pos      = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        x        = self.emb(tokens) + self.pe(pos)    # (B, L, D)
        x        = self.enc(x, src_key_padding_mask=pad_mask)
        x        = self.norm(x)
        # CLS token is position 0 (always [CLS] token)
        drug_cls = x[:, 0, :]                          # (B, D)
        return drug_cls, x                             # cls + full sequence


# ─── C. Expression Residual MLP Encoder ──────────────────────────────────────
class ExpressionEncoder(nn.Module):
    """
    Residual MLP: 1024 → 512 → 512 → 256
    Each stage is a ResidualBlock with skip connections.
    """
    def __init__(self, in_dim, hidden_dims, out_dim, dropout):
        super().__init__()
        dims   = [in_dim] + hidden_dims + [out_dim]
        blocks = []
        for i in range(len(dims) - 1):
            blocks.append(ResidualBlock(dims[i], dims[i+1], dropout))
        self.net = nn.Sequential(*blocks)

    def forward(self, x): return self.net(x)


# ─── D. Mutation Residual MLP Encoder ────────────────────────────────────────
class MutationEncoder(nn.Module):
    """
    Residual MLP: 512 → 256 → 256
    Input is binary (0/1 functional mutation per gene).
    """
    def __init__(self, in_dim, hidden_dims, out_dim, dropout):
        super().__init__()
        dims   = [in_dim] + hidden_dims + [out_dim]
        blocks = []
        for i in range(len(dims) - 1):
            blocks.append(ResidualBlock(dims[i], dims[i+1], dropout))
        self.net = nn.Sequential(*blocks)

    def forward(self, x): return self.net(x)


# ─── E. Gated Genomic Fusion (GLU) ───────────────────────────────────────────
class GatedGenomicFusion(nn.Module):
    """
    Fuses expression and mutation encodings with a learned gate:
        g   = sigmoid(W_g · [expr ∥ mut])
        out = g ⊙ expr + (1 − g) ⊙ mut
    High-mutation cell lines → gate opens mutation channel more.
    Low-mutation cell lines  → gate suppresses mutation channel.
    """
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, expr, mut):
        g   = self.gate(torch.cat([expr, mut], dim=-1))   # (B, dim)
        out = g * expr + (1.0 - g) * mut                  # (B, dim)
        return self.norm(out)


# ─── F. Cross-Modal Attention ────────────────────────────────────────────────
class CrossModalAttention(nn.Module):
    """
    Two parallel cross-attention paths:

    Path A — Drug→Genomic:
        genomic (Q) → drug_seq (K, V) → cross_genomic
        "Which drug chemical substructures matter given this cell's genomics?"

    Path B — Genomic→Drug  (conditioned):
        [drug_cls + genomic_context] (Q) → drug_seq (K, V) → cross_drug
        "Given this genomic profile, which parts of the drug are most relevant?"
    """
    def __init__(self, drug_dim, genomic_dim, n_heads, dropout):
        super().__init__()
        # Project genomic to drug_dim for cross-attention
        self.genomic_proj = nn.Linear(genomic_dim, drug_dim)

        # Path A: genomic attends over drug sequence
        self.attn_g2d = nn.MultiheadAttention(
            drug_dim, n_heads, dropout=dropout, batch_first=True)

        # Path B: drug_cls conditioned on genomic attends over drug sequence
        self.cond_proj = nn.Linear(drug_dim + drug_dim, drug_dim)
        self.attn_d2d  = nn.MultiheadAttention(
            drug_dim, n_heads, dropout=dropout, batch_first=True)

        self.norm_a = nn.LayerNorm(drug_dim)
        self.norm_b = nn.LayerNorm(drug_dim)

    def forward(self, drug_cls, drug_seq, genomic, return_attn=False):
        """
        drug_cls : (B, drug_dim=128)
        drug_seq : (B, L, drug_dim=128)
        genomic  : (B, genomic_dim=256)
        """
        # ── Path A: genomic → drug_seq ────────────────────────────────────
        g_proj = self.genomic_proj(genomic).unsqueeze(1)   # (B, 1, drug_dim)
        g_proj = self.norm_a(g_proj)
        cross_g, attn_w = self.attn_g2d(
            g_proj, drug_seq, drug_seq,
            need_weights=return_attn, average_attn_weights=False)
        cross_genomic = (g_proj + cross_g).squeeze(1)      # (B, drug_dim=128)

        # ── Path B: conditioned drug_cls → drug_seq ───────────────────────
        cond    = self.cond_proj(torch.cat([drug_cls, cross_genomic], dim=-1))
        cond    = self.norm_b(cond.unsqueeze(1))           # (B, 1, drug_dim)
        cross_d, _ = self.attn_d2d(
            cond, drug_seq, drug_seq, need_weights=False)
        cross_drug = (cond + cross_d).squeeze(1)           # (B, drug_dim=128)

        if return_attn:
            return cross_drug, cross_genomic, attn_w
        return cross_drug, cross_genomic, None


# ─── G. Fusion MLP ────────────────────────────────────────────────────────────
class FusionMLP(nn.Module):
    def __init__(self, in_dim, hidden_dims, dropout):
        super().__init__()
        dims   = [in_dim] + hidden_dims
        blocks = []
        for i in range(len(dims) - 1):
            blocks.append(ResidualBlock(dims[i], dims[i+1], dropout))
        self.net = nn.Sequential(*blocks)

    def forward(self, x): return self.net(x)


# ─── H. Uncertainty-Weighted Multi-Task Loss (Kendall et al. 2018) ───────────
class UncertaintyWeightedLoss(nn.Module):
    """
    Learnable log-variance parameters s1, s2 automatically balance two tasks.
    L = exp(-s1)*MSE(IC50) + s1 + exp(-s2)*MSE(AUC) + s2
    """
    def __init__(self):
        super().__init__()
        self.log_var_ic50 = nn.Parameter(torch.zeros(1))
        self.log_var_auc  = nn.Parameter(torch.zeros(1))

    def forward(self, pred_ic50, true_ic50, pred_auc, true_auc):
        loss_ic50 = F.mse_loss(pred_ic50, true_ic50)
        loss_auc  = F.mse_loss(pred_auc,  true_auc)
        # Uncertainty weighting
        loss = (torch.exp(-self.log_var_ic50) * loss_ic50 + self.log_var_ic50 +
                torch.exp(-self.log_var_auc)  * loss_auc  + self.log_var_auc)
        return loss.squeeze()


# ─── I. Full DrugGenomicTransformer ──────────────────────────────────────────
class DrugGenomicTransformer(nn.Module):
    def __init__(self, cfg: Config, vocab_size: int):
        super().__init__()
        D = cfg.DRUG_D_MODEL   # 128

        # Stage 1 — Three independent encoders
        self.drug_enc = DrugTransformerEncoder(
            vocab_size, D, cfg.DRUG_N_HEADS, cfg.DRUG_N_LAYERS,
            cfg.DRUG_DIM_FF, cfg.SMILES_MAX_LEN, cfg.DROPOUT)

        self.expr_enc = ExpressionEncoder(
            cfg.TOP_GENES, cfg.EXPR_HIDDEN, cfg.EXPR_OUT, cfg.DROPOUT)

        self.mut_enc = MutationEncoder(
            cfg.TOP_MUT_GENES, cfg.MUT_HIDDEN, cfg.MUT_OUT, cfg.DROPOUT)

        # Stage 2 — Gated Genomic Fusion (GLU)
        self.genomic_fusion = GatedGenomicFusion(cfg.EXPR_OUT)  # 256

        # Stage 3 — Cross-Modal Attention
        self.cross_attn = CrossModalAttention(
            drug_dim=D, genomic_dim=cfg.EXPR_OUT,
            n_heads=cfg.DRUG_N_HEADS, dropout=cfg.DROPOUT)

        # Stage 4 — Fusion MLP
        # Input: drug_cls(128) + genomic(256) + cross_drug(128) + cross_genomic(128) = 640
        self.fusion_mlp = FusionMLP(cfg.FUSION_DIM, cfg.FUSION_HIDDEN, cfg.DROPOUT)

        # Prediction heads
        head_in = cfg.FUSION_HIDDEN[-1]   # 160
        self.head_ic50 = nn.Sequential(
            nn.Linear(head_in, head_in // 2), nn.GELU(),
            nn.Dropout(cfg.DROPOUT), nn.Linear(head_in // 2, 1))
        self.head_auc = nn.Sequential(
            nn.Linear(head_in, head_in // 2), nn.GELU(),
            nn.Dropout(cfg.DROPOUT), nn.Linear(head_in // 2, 1))

        # Uncertainty-weighted loss
        self.loss_fn = UncertaintyWeightedLoss()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, smiles, expr, mut, return_attn=False):
        # Stage 1
        drug_cls, drug_seq = self.drug_enc(smiles)
        expr_enc           = self.expr_enc(expr)
        mut_enc            = self.mut_enc(mut)

        # Stage 2 — Gated fusion
        genomic = self.genomic_fusion(expr_enc, mut_enc)   # (B, 256)

        # Stage 3 — Cross-modal attention
        cross_drug, cross_genomic, attn_w = self.cross_attn(
            drug_cls, drug_seq, genomic, return_attn=return_attn)

        # Stage 4 — Fusion MLP
        fused   = torch.cat([drug_cls, genomic, cross_drug, cross_genomic], dim=-1)
        fused   = self.fusion_mlp(fused)                   # (B, 160)

        p_ic50  = self.head_ic50(fused).squeeze(-1)
        p_auc   = self.head_auc(fused).squeeze(-1)

        if return_attn:
            return p_ic50, p_auc, attn_w
        return p_ic50, p_auc

    def compute_loss(self, smiles, expr, mut, ic50, auc):
        p_ic50, p_auc = self.forward(smiles, expr, mut)
        return self.loss_fn(p_ic50, ic50, p_auc, auc), p_ic50, p_auc


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# § 8  TRAINING
# ══════════════════════════════════════════════════════════════════════════════
class EarlyStopping:
    def __init__(self, patience=20, delta=1e-4):
        self.patience = patience; self.delta = delta
        self.best = float('inf'); self.counter = 0; self.state = None
    def __call__(self, loss, model):
        if loss < self.best - self.delta:
            self.best = loss; self.counter = 0
            self.state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
        return self.counter >= self.patience
    def restore(self, model):
        if self.state:
            dev = next(model.parameters()).device
            model.load_state_dict({k: v.to(dev) for k, v in self.state.items()})


def to_dev(batch, device):
    return [t.to(device, non_blocking=True) if torch.is_tensor(t) else t
            for t in batch]


def train_epoch(model, loader, optimizer, scaler, device, use_amp, clip):
    model.train()
    total = 0.; n = 0
    optimizer.zero_grad(set_to_none=True)

    for batch in loader:
        smi, expr, mut, ic50, auc = to_dev(batch, device)
        ctx = torch.cuda.amp.autocast(dtype=torch.float16) if use_amp \
              else torch.enable_grad().__class__()
        with ctx:
            loss, _, _ = model.compute_loss(smi, expr, mut, ic50, auc)

        if use_amp and scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)
        total += loss.item() * len(ic50); n += len(ic50)

    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, use_amp=False):
    model.eval()
    pi_ic50, ti_ic50 = [], []
    pi_auc,  ti_auc  = [], []
    tot_loss = 0.; n = 0

    for batch in loader:
        smi, expr, mut, ic50, auc = to_dev(batch, device)
        ctx = torch.cuda.amp.autocast(dtype=torch.float16) if use_amp \
              else torch.no_grad().__class__()
        with ctx:
            loss, p_ic, p_auc = model.compute_loss(smi, expr, mut, ic50, auc)

        tot_loss += loss.item() * len(ic50); n += len(ic50)
        pi_ic50.extend(p_ic.float().cpu().numpy())
        ti_ic50.extend(ic50.float().cpu().numpy())
        pi_auc.extend(p_auc.float().cpu().numpy())
        ti_auc.extend(auc.float().cpu().numpy())

    pi_ic50, ti_ic50 = np.array(pi_ic50), np.array(ti_ic50)
    pi_auc,  ti_auc  = np.array(pi_auc),  np.array(ti_auc)

    def metrics(p, t):
        r, _   = pearsonr(t, p);   rho, _ = spearmanr(t, p)
        rmse   = float(np.sqrt(np.mean((p-t)**2)))
        r2     = 1 - np.sum((t-p)**2)/np.sum((t-t.mean())**2)
        return {"pearson":r,"spearman":rho,"rmse":rmse,"r2":r2}

    return {
        "loss"   : tot_loss / n,
        "ic50"   : metrics(pi_ic50, ti_ic50),
        "auc"    : metrics(pi_auc,  ti_auc),
        "preds_ic50": pi_ic50, "trues_ic50": ti_ic50,
        "preds_auc" : pi_auc,  "trues_auc"  : ti_auc,
    }


def train_model(model, tr_dl, va_dl, cfg):
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS, eta_min=cfg.LR * 0.01)
    scaler    = torch.cuda.amp.GradScaler() if cfg.USE_AMP else None
    es        = EarlyStopping(cfg.PATIENCE)
    hist      = {"train":[], "val":[], "pearson_ic50":[], "pearson_auc":[],
                 "log_var_ic50":[], "log_var_auc":[]}

    print("\n" + "═"*88)
    print(f"{'Ep':>5}  {'TrLoss':>8}  {'VaLoss':>8}  "
          f"{'r_IC50':>7}  {'r_AUC':>7}  {'R2_IC50':>8}  "
          f"{'RMSE_IC50':>10}  {'Time':>5}")
    print("─"*88)

    for ep in range(1, cfg.EPOCHS + 1):
        t0      = time.time()
        tr_loss = train_epoch(model, tr_dl, optimizer, scaler,
                              cfg.DEVICE, cfg.USE_AMP, cfg.CLIP_GRAD)
        va      = evaluate(model, va_dl, cfg.DEVICE, cfg.USE_AMP)
        scheduler.step()

        hist["train"].append(tr_loss); hist["val"].append(va["loss"])
        hist["pearson_ic50"].append(va["ic50"]["pearson"])
        hist["pearson_auc"].append(va["auc"]["pearson"])
        hist["log_var_ic50"].append(model.loss_fn.log_var_ic50.item())
        hist["log_var_auc"].append(model.loss_fn.log_var_auc.item())

        if ep % 5 == 0 or ep == 1:
            print(f"{ep:>5}  {tr_loss:>8.4f}  {va['loss']:>8.4f}  "
                  f"{va['ic50']['pearson']:>7.4f}  {va['auc']['pearson']:>7.4f}  "
                  f"{va['ic50']['r2']:>8.4f}  {va['ic50']['rmse']:>10.4f}  "
                  f"{time.time()-t0:>4.1f}s")

        if es(va["loss"], model):
            print(f"\n[EARLY STOP] epoch {ep}  (best ≈ epoch {ep-cfg.PATIENCE})")
            break

    es.restore(model)
    print("═"*88)
    return hist


# ══════════════════════════════════════════════════════════════════════════════
# § 9  MC-DROPOUT UNCERTAINTY
# ══════════════════════════════════════════════════════════════════════════════
def mc_dropout_predict(model, loader, n_samples, device):
    model.train()   # keep dropout active
    all_ic50 = []
    with torch.no_grad():
        for _ in range(n_samples):
            bp = []
            for batch in loader:
                smi, expr, mut, _, _ = to_dev(batch, device)
                p, _ = model(smi, expr, mut)
                bp.extend(p.float().cpu().numpy())
            all_ic50.append(bp)
    trues = []
    for batch in loader:
        trues.extend(batch[3].numpy()); break
    model.eval()
    arr = np.array(all_ic50)
    return arr.mean(0), arr.std(0), np.array(trues)


# ══════════════════════════════════════════════════════════════════════════════
# § 10  BASELINES
# ══════════════════════════════════════════════════════════════════════════════
def run_baselines(tr_df, te_df, expr_dict, mut_dict, gene_list, mut_gene_list):
    """Run Ridge and Random Forest baselines for fair comparison."""
    def df2xy(df):
        X_expr = np.stack([expr_dict[m] for m in df["_MODEL_ID"]])
        X_mut  = np.stack([mut_dict.get(m, np.zeros(len(mut_gene_list),
                           dtype=np.float32)) for m in df["_MODEL_ID"]])
        return np.hstack([X_expr, X_mut]), df["LN_IC50"].values

    X_tr, y_tr = df2xy(tr_df)
    X_te, y_te = df2xy(te_df)

    results = {}
    for name, model in [
        ("Ridge",         Ridge(alpha=1.0)),
        ("RandomForest",  RandomForestRegressor(n_estimators=100, n_jobs=-1,
                                                random_state=cfg.SEED))]:
        print(f"[BASE] {name} … ", end="", flush=True)
        model.fit(X_tr, y_tr)
        y_hat = model.predict(X_te)
        r,_   = pearsonr(y_te, y_hat)
        rmse  = float(np.sqrt(np.mean((y_hat-y_te)**2)))
        r2    = float(r2_score(y_te, y_hat))
        rho,_ = spearmanr(y_te, y_hat)
        results[name] = {"pearson":r,"spearman":rho,"rmse":rmse,"r2":r2}
        print(f"  Pearson={r:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# § 11  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════
def plot_training(hist, out):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    fig.suptitle("DrugGenomicTransformer — Training", fontweight='bold')

    axes[0].plot(hist["train"], color="steelblue", label="Train")
    axes[0].plot(hist["val"],   color="coral",     label="Val")
    axes[0].set_title("Uncertainty-Weighted Loss"); axes[0].legend(); axes[0].grid(alpha=.3)

    axes[1].plot(hist["pearson_ic50"], color="seagreen",  label="IC50")
    axes[1].plot(hist["pearson_auc"],  color="mediumorchid", label="AUC")
    axes[1].set_title("Val Pearson r"); axes[1].legend(); axes[1].grid(alpha=.3)

    axes[2].plot(hist["log_var_ic50"], color="darkorange", label="IC50")
    axes[2].plot(hist["log_var_auc"],  color="royalblue",  label="AUC")
    axes[2].set_title("Learnable Log-Variance (task balance)"); axes[2].legend(); axes[2].grid(alpha=.3)

    axes[3].scatter(range(len(hist["pearson_ic50"])),
                    hist["pearson_ic50"], s=4, c="seagreen", alpha=0.5)
    axes[3].set_title("IC50 Pearson progression"); axes[3].grid(alpha=.3)

    for ax in axes: ax.set_xlabel("Epoch")
    plt.tight_layout()
    p = os.path.join(out, "01_training.png")
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"[PLOT] {p}")


def plot_scatter(preds, trues, title, out, fname):
    r, _ = pearsonr(trues, preds); rho, _ = spearmanr(trues, preds)
    rmse = np.sqrt(np.mean((preds-trues)**2))
    r2   = 1 - np.sum((trues-preds)**2)/np.sum((trues-trues.mean())**2)
    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(trues, preds, s=7, alpha=0.25, color="steelblue", rasterized=True)
    lo, hi = min(trues.min(),preds.min()), max(trues.max(),preds.max())
    ax.plot([lo,hi],[lo,hi],'r--',lw=1.5)
    ax.set(xlabel="True", ylabel="Predicted",
           title=f"{title}\nr={r:.3f}  ρ={rho:.3f}  RMSE={rmse:.3f}  R²={r2:.3f}")
    ax.grid(alpha=0.3)
    p = os.path.join(out, fname)
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"[PLOT] {p}")


def plot_uncertainty(means, stds, trues, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(stds, np.abs(means-trues), s=6, alpha=0.2, color="darkorange", rasterized=True)
    axes[0].set(xlabel="MC-Dropout Std", ylabel="|Error|", title="Uncertainty Calibration")
    axes[0].grid(alpha=0.3)
    axes[1].hist(stds, bins=60, color="steelblue", edgecolor='white', lw=0.3)
    axes[1].set(xlabel="Pred Std", title="Uncertainty Distribution"); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(out, "04_uncertainty.png")
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"[PLOT] {p}")


def plot_gating(model, te_dl, out, device):
    """Visualise per-sample gate values — shows how much mutation vs expression is used."""
    model.eval()
    gates = []
    with torch.no_grad():
        for batch in te_dl:
            smi, expr, mut, _, _ = to_dev(batch, device)
            expr_enc = model.expr_enc(expr)
            mut_enc  = model.mut_enc(mut)
            g = model.genomic_fusion.gate(
                torch.cat([expr_enc, mut_enc], dim=-1)).mean(dim=1)
            gates.extend(g.float().cpu().numpy())
    gates = np.array(gates)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(gates, bins=50, color="mediumseagreen", edgecolor='white', lw=0.3)
    ax.axvline(gates.mean(), color='red', ls='--', lw=1.5,
               label=f"Mean gate = {gates.mean():.3f}")
    ax.set(xlabel="Gate value g (0=use mutation, 1=use expression)",
           ylabel="Count", title="Gated Genomic Fusion — Gate Distribution")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(out, "05_gate_distribution.png")
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"[PLOT] {p}")


def plot_attn_heatmap(attn_w, drug_name, out):
    if attn_w is None: return
    avg = attn_w.mean(axis=0).squeeze()
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.bar(range(len(avg)), avg, color="steelblue", width=0.8)
    ax.set(xlabel="SMILES Token Position", ylabel="Attention Weight",
           title=f"Genomic→Drug Attention: {drug_name}")
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    p = os.path.join(out, f"06_attn_{drug_name[:20].replace('/','_')}.png")
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close(); print(f"[PLOT] {p}")


def print_final_results(te_res, baselines):
    print("\n" + "╔" + "═"*72 + "╗")
    print("║{:^72}║".format("  FINAL TEST RESULTS — DrugGenomicTransformer  "))
    print("╠" + "═"*72 + "╣")
    print(f"║  {'Metric':<18}  {'DGT (IC50)':>12}  {'DGT (AUC)':>10}  "
          f"{'Ridge':>8}  {'RF':>8} ║")
    print("╠" + "─"*72 + "╣")
    bl_r  = baselines.get("Ridge",{}).get("pearson","—")
    bl_rf = baselines.get("RandomForest",{}).get("pearson","—")
    for metric in ["pearson","spearman","rmse","r2"]:
        vi = te_res["ic50"][metric]; va = te_res["auc"][metric]
        br_ = f"{bl_r:.4f}"  if isinstance(bl_r,  float) else bl_r
        brf = f"{bl_rf:.4f}" if isinstance(bl_rf, float) else bl_rf
        if metric in baselines.get("Ridge",{}):
            br_ = f"{baselines['Ridge'][metric]:.4f}"
        if metric in baselines.get("RandomForest",{}):
            brf = f"{baselines['RandomForest'][metric]:.4f}"
        print(f"║  {metric:<18}  {vi:>12.4f}  {va:>10.4f}  {br_:>8}  {brf:>8} ║")
    print("╚" + "═"*72 + "╝\n")


# ══════════════════════════════════════════════════════════════════════════════
# § 12  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n╔" + "═"*70 + "╗")
    print("║" + "  DrugGenomicTransformer — Multi-Modal Drug Response Prediction".center(70) + "║")
    print("╚" + "═"*70 + "╝\n")

    # ── 1. Load ───────────────────────────────────────────────────────────
    expr       = load_expression(cfg.DATA_DIR)
    model_meta = load_model_meta(cfg.DATA_DIR)
    gdsc       = load_gdsc(cfg.DATA_DIR)
    drug_annot = load_drug_annot(cfg.DATA_DIR)
    maf        = load_mutations(cfg.DATA_DIR)

    # ── 2. Merge ──────────────────────────────────────────────────────────
    merged, expr_sub = merge_all(expr, model_meta, gdsc, drug_annot, maf)

    # ── 3. Gene expression features ───────────────────────────────────────
    gene_list = top_variable_genes(expr_sub, cfg.TOP_GENES)
    expr_dict, scaler_expr = build_expr_dict(expr_sub, gene_list, fit=True)
    print(f"[FEAT] Genes : {len(gene_list)} most variable, Z-scored")

    # ── 4. Mutation features ──────────────────────────────────────────────
    all_ids = list(expr_sub.index)
    mut_dict, mut_gene_list = build_mutation_binary(maf, all_ids,
                                                     top_n=cfg.TOP_MUT_GENES)
    print(f"[FEAT] Mutations : {len(mut_gene_list)} genes, binary functional encoding")

    # ── 5. SMILES tokeniser ───────────────────────────────────────────────
    tok = ChemSMILESTokenizer(merged["CanonicalSMILES"].tolist(), cfg.SMILES_MAX_LEN)

    # ── 6. Cell-line-disjoint split ───────────────────────────────────────
    cells = merged["_MODEL_ID"].unique()
    rng   = np.random.default_rng(cfg.SEED); rng.shuffle(cells)
    n  = len(cells); nte = int(n*cfg.TEST_FRAC); nva = int(n*cfg.VAL_FRAC)
    te_c  = set(cells[:nte]); va_c = set(cells[nte:nte+nva])
    tr_c  = set(cells[nte+nva:])
    tr_df = merged[merged["_MODEL_ID"].isin(tr_c)].reset_index(drop=True)
    va_df = merged[merged["_MODEL_ID"].isin(va_c)].reset_index(drop=True)
    te_df = merged[merged["_MODEL_ID"].isin(te_c)].reset_index(drop=True)
    print(f"\n[SPLIT] Train {len(tr_df):,}  Val {len(va_df):,}  Test {len(te_df):,}")

    def mk_ds(df): return DGTDataset(df, expr_dict, mut_dict, tok)
    kw = dict(batch_size=cfg.BATCH_SIZE, num_workers=0, pin_memory=True)
    tr_dl = DataLoader(mk_ds(tr_df), shuffle=True,  **kw)
    va_dl = DataLoader(mk_ds(va_df), shuffle=False, **kw)
    te_dl = DataLoader(mk_ds(te_df), shuffle=False, **kw)

    # ── 7. Build model ────────────────────────────────────────────────────
    model = DrugGenomicTransformer(cfg, tok.vocab_size).to(cfg.DEVICE)
    print(f"\n[MODEL] Parameters : {n_params(model):,}  ({n_params(model)/1e6:.2f}M)")
    lv = n_params(model.loss_fn)
    print(f"         of which log-variance (task balance): {lv} learnable scalars")
    print(f"[MODEL] Drug Encoder    : {cfg.DRUG_N_LAYERS}-layer Pre-LN Transformer "
          f"(chemical-aware vocab={tok.vocab_size})")
    print(f"[MODEL] Expr Encoder    : Residual MLP "
          f"{cfg.TOP_GENES}→{'→'.join(map(str,cfg.EXPR_HIDDEN))}→{cfg.EXPR_OUT}")
    print(f"[MODEL] Mut Encoder     : Residual MLP "
          f"{cfg.TOP_MUT_GENES}→{'→'.join(map(str,cfg.MUT_HIDDEN))}→{cfg.MUT_OUT}")
    print(f"[MODEL] Genomic Fusion  : GLU (g⊙expr + (1-g)⊙mut)")
    print(f"[MODEL] Cross-Attn      : 2-path parallel (Genomic→Drug, Drug→Drug_cond)")
    print(f"[MODEL] Fusion MLP      : {cfg.FUSION_DIM}→"
          f"{'→'.join(map(str,cfg.FUSION_HIDDEN))}")
    print(f"[MODEL] Loss            : Uncertainty-weighted multi-task (Kendall 2018)")

    # ── 8. Baselines ──────────────────────────────────────────────────────
    print("\n[BASELINES]")
    baselines = run_baselines(tr_df, te_df, expr_dict, mut_dict,
                              gene_list, mut_gene_list)

    # ── 9. Train ──────────────────────────────────────────────────────────
    print(f"\n[TRAIN] Up to {cfg.EPOCHS} epochs …")
    hist = train_model(model, tr_dl, va_dl, cfg)

    # ── 10. Test ──────────────────────────────────────────────────────────
    te_res = evaluate(model, te_dl, cfg.DEVICE, cfg.USE_AMP)
    print_final_results(te_res, baselines)

    # ── 11. MC-Dropout ────────────────────────────────────────────────────
    print("[UNCERTAINTY] MC-Dropout (30 passes) … ", end="", flush=True)
    mc_mean, mc_std, mc_true = mc_dropout_predict(
        model, te_dl, 30, cfg.DEVICE)
    print(f"  pred_std = {mc_std.mean():.4f} ± {mc_std.std():.4f}")

    # ── 12. Attention snapshot ────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        for batch in te_dl:
            smi, expr_b, mut_b, _, _ = to_dev(batch, cfg.DEVICE)
            _, _, attn = model(smi[:1], expr_b[:1], mut_b[:1], return_attn=True)
            attn_np = attn[0].float().cpu().numpy() if attn is not None else None
            first_drug = te_df["DRUG_NAME"].iloc[0] if "DRUG_NAME" in te_df.columns else "drug_0"
            break

    # ── 13. Save ──────────────────────────────────────────────────────────
    ckpt = os.path.join(cfg.OUTPUT_DIR, "dgt_best.pt")
    torch.save({
        "state_dict"   : model.state_dict(),
        "vocab_size"   : tok.vocab_size,
        "gene_list"    : gene_list,
        "mut_gene_list": mut_gene_list,
        "scaler_mean"  : scaler_expr.mean_,
        "scaler_scale" : scaler_expr.scale_,
        "test_ic50"    : te_res["ic50"],
        "test_auc"     : te_res["auc"],
    }, ckpt)
    print(f"[SAVE] {ckpt}")

    # ── 14. Plots ─────────────────────────────────────────────────────────
    plot_training(hist, cfg.OUTPUT_DIR)
    plot_scatter(te_res["preds_ic50"], te_res["trues_ic50"],
                 "DGT Test — LN_IC50", cfg.OUTPUT_DIR, "02_scatter_ic50.png")
    plot_scatter(te_res["preds_auc"],  te_res["trues_auc"],
                 "DGT Test — AUC",     cfg.OUTPUT_DIR, "03_scatter_auc.png")
    plot_uncertainty(mc_mean, mc_std, mc_true, cfg.OUTPUT_DIR)
    plot_gating(model, te_dl, cfg.OUTPUT_DIR, cfg.DEVICE)
    plot_attn_heatmap(attn_np, first_drug, cfg.OUTPUT_DIR)

    print(f"\n[DONE] All outputs → {cfg.OUTPUT_DIR}")
    return model, hist, te_res


if __name__ == "__main__":
    main()
