"""Receiver-response scores for ligand-receptor pairs (experimental).

An LR score built from ligand and receptor expression alone did not recover
receptor knockouts in the Perturb-map Visium data (Dhainaut et al., Cell 2022,
GEO GSE193460): on held-out sections the stLearn-style score gave AUROC 0.58
for IFNG-IFNGR2 in Ifngr2-knockout lesions, against 0.72 for the target-gene
response of the receiving spots. This module adds that response term.

The response score is not ligand-specific. Ligands that drive the same pathway
share target genes (in the same data, the IL-27 and type I interferon responses
dropped with the IFNG response although their receptors were intact), so a
response score says that a pathway is active in the receiver, not which of its
ligands drives it. `signature_overlap` reports how much each pair's signature
shares with the others.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import scipy.sparse
from anndata import AnnData
from scipy.spatial import cKDTree

from .ligand_receptors import LRPairs

__all__ = ["run_response", "signature_overlap"]


def _neighbour_mean_operator(xy: np.ndarray, radius: float) -> scipy.sparse.csr_matrix:
    """Row-normalised matrix W with W[i, j] = 1/n_i for spots j within radius of i,
    spot i included."""
    tree = cKDTree(xy)
    neighbours = tree.query_ball_point(xy, radius)
    rows = np.repeat(np.arange(len(neighbours)), [len(n) for n in neighbours])
    cols = np.concatenate([np.asarray(n, dtype=int) for n in neighbours])
    w = scipy.sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(xy), len(xy))
    )
    counts = np.asarray(w.sum(axis=1)).ravel()
    return scipy.sparse.diags(1.0 / counts) @ w


def _default_radius(xy: np.ndarray) -> float:
    """2.5 nearest-neighbour spacings: two rings of Visium spots."""
    d, _ = cKDTree(xy).query(xy, 2)
    return 2.5 * float(np.median(d[:, 1]))


def _column(adata: AnnData, gene: str, layer: str | None) -> np.ndarray:
    x = adata[:, gene].layers[layer] if layer else adata[:, gene].X
    if scipy.sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=float).ravel()


def _pct_rank(v: np.ndarray) -> np.ndarray:
    return pd.Series(v).rank(pct=True).to_numpy()


def _top_genes(
    weights: pd.Series, present: set[str], exclude: set[str], n_top: int
) -> pd.Series:
    w = weights[[g for g in weights.index if g in present and g not in exclude]]
    return w.sort_values(ascending=False).head(n_top)


def signature_overlap(
    signatures: Mapping[str, pd.Series], n_top: int = 50
) -> pd.DataFrame:
    """Jaccard index between the top `n_top` positive genes of each pair of
    signatures. A high value means the two ligands' responses cannot be told
    apart by these scores."""
    tops = {
        k: set(v.sort_values(ascending=False).head(n_top).index)
        for k, v in signatures.items()
    }
    keys = list(tops)
    out = pd.DataFrame(0.0, index=keys, columns=keys)
    for a in keys:
        for b in keys:
            union = tops[a] | tops[b]
            out.loc[a, b] = len(tops[a] & tops[b]) / len(union) if union else 0.0
    return out


def run_response(
    adata: AnnData,
    lrs: LRPairs,
    signatures: Mapping[str, pd.Series],
    radius: float | None = None,
    n_top: int = 50,
    layer: str | None = None,
    spatial_key: str = "spatial",
    key_added: str = "lr_response",
) -> AnnData:
    """Scores each LR pair in each spot by the response of the receiving spot.

    Experimental. See the module docstring for what the score can and cannot say.

    Parameters
    ----------
    adata: AnnData
        Log-normalised expression in X (or in `layer`), coordinates in
        obsm[spatial_key].
    lrs: LRPairs
        The pairs to score. Pairs whose ligand has no signature are skipped.
    signatures: dict
        Ligand gene symbol -> pd.Series of target-gene weights (gene symbols as
        index; larger means more induced), e.g. a CytoSig or NicheNet column with
        its index mapped to the data's symbols.
    radius: float
        Neighbourhood radius for the ligand term, in obsm[spatial_key] units.
        Default: 2.5 nearest-neighbour spacings (two rings of Visium spots).
    n_top: int
        Number of highest-weighted signature genes to use. The pair's own
        ligand and receptor genes are always left out.
    layer: str
        Layer to read expression from; X if None.
    spatial_key: str
        obsm key of the coordinates.
    key_added: str
        Results go to obsm[f"{key_added}_response"] (receiver response, the
        recommended score), obsm[f"{key_added}_combined"] (rank product of
        neighbourhood ligand, receptor and response) and uns[key_added]
        (per-pair gene counts and signature overlap).

    Returns
    -------
    adata, changed in place.
    """
    if spatial_key not in adata.obsm:
        raise ValueError(f"adata.obsm has no {spatial_key!r} coordinates")
    xy = np.asarray(adata.obsm[spatial_key], dtype=float)[:, :2]
    if radius is None:
        radius = _default_radius(xy)
    w = _neighbour_mean_operator(xy, radius)

    present = set(adata.var_names)
    pairs = pd.DataFrame(
        {"ligand": lrs.ligands(), "receptor": lrs.receptors()}, index=lrs.names()
    )
    pairs = pairs[
        pairs.ligand.isin(signatures)
        & pairs.ligand.isin(present)
        & pairs.receptor.isin(present)
    ]
    if pairs.empty:
        raise ValueError(
            "no LR pair has a signature for its ligand and both genes in adata"
        )

    gene_cache: dict[str, np.ndarray] = {}

    def z(gene: str) -> np.ndarray:
        if gene not in gene_cache:
            v = _column(adata, gene, layer)
            sd = v.std()
            gene_cache[gene] = (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)
        return gene_cache[gene]

    response = {}
    combined = {}
    info = []
    for name, (lig, rec) in pairs.iterrows():
        top = _top_genes(signatures[lig], present, {lig, rec}, n_top)
        if top.empty:
            continue
        weights = top.to_numpy(dtype=float)
        score = sum(wt * z(g) for g, wt in zip(top.index, weights, strict=True))
        score = score / np.abs(weights).sum()
        lig_nb = w @ _column(adata, lig, layer)
        rec_spot = _column(adata, rec, layer)
        response[name] = score
        combined[name] = _pct_rank(lig_nb) * _pct_rank(rec_spot) * _pct_rank(score)
        info.append({"lr": name, "ligand": lig, "receptor": rec, "n_genes": len(top)})

    obs_names = adata.obs_names
    adata.obsm[f"{key_added}_response"] = pd.DataFrame(response, index=obs_names)
    adata.obsm[f"{key_added}_combined"] = pd.DataFrame(combined, index=obs_names)
    used = {lig: signatures[lig] for lig in pairs.ligand.unique()}
    overlap = signature_overlap(used, n_top=n_top)
    table = pd.DataFrame(info).set_index("lr")
    if len(overlap) > 1:
        off = overlap.where(~np.eye(len(overlap), dtype=bool))
        table["max_overlap"] = table.ligand.map(off.max(axis=1))
        table["most_similar_ligand"] = table.ligand.map(off.idxmax(axis=1))
    adata.uns[key_added] = {
        "pairs": table,
        "radius": float(radius),
        "n_top": int(n_top),
    }
    return adata
