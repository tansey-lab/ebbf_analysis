"""Synthetic scRNAseq atlases shaped like each real reference input (tests only)."""
import json, os
import numpy as np, pandas as pd, anndata as ad
from scipy.sparse import csr_matrix

from ebbf_analysis.references.files import REFERENCE_FILES

RNG = np.random.default_rng(7)
GENES = [f"G{i:02d}" for i in range(80)] + ["CCL5"]

def counts(labels, classes, rng=None):
    """Poisson counts with 6 marker genes per class; variable depth."""
    rng = RNG if rng is None else rng
    n, g = len(labels), len(GENES)
    lam = np.full((len(classes), g), 0.3)
    for k, c in enumerate(classes):
        lam[k, (6 * k) % 78: (6 * k) % 78 + 6] = 6.0
    idx = np.array([classes.index(l) for l in labels])
    depth = rng.uniform(0.5, 2.0, n)[:, None]
    return rng.poisson(lam[idx] * depth).astype(np.float32)

def cellxgene(labels_by_col, strata, n_per, primary_frac=0.9, extra_obs=None):
    """CellxGene layout: normalized .X, counts in .raw, Ensembl ids with symbols
    in var['feature_name'] (one empty and one duplicated symbol)."""
    first = list(labels_by_col)[0]
    labs = [l for l in labels_by_col[first] for _ in range(n_per[l])]
    n = len(labs)
    obs = pd.DataFrame({first: labs}, index=[f"c{i}" for i in range(n)])
    for col, fn in list(labels_by_col.items())[1:]:
        obs[col] = [fn(l, i) for i, l in enumerate(labs)]
    obs["assay"] = RNG.choice(strata, n, p=np.linspace(1, 2, len(strata)) / np.linspace(1, 2, len(strata)).sum())
    obs["is_primary_data"] = RNG.uniform(size=n) < primary_frac
    for k, v in (extra_obs or {}).items():
        obs[k] = v(n)
    X = counts(labs, sorted(set(labs)))
    sym = list(GENES); sym[10] = sym[11]                        # ambiguous symbol
    var = pd.DataFrame({"feature_name": sym}, index=[f"ENSG{i:05d}" for i in range(len(GENES))])
    a = ad.AnnData(X=csr_matrix(X), obs=obs, var=var)
    a.raw = a.copy()
    a.X = csr_matrix(np.log1p(X))                               # "normalized" main matrix
    return a

def write_all(root):
    """Write the synthetic atlases into `root` in the layout of <deposit>/references."""
    os.makedirs(root, exist_ok=True)
    W = lambda a, name: (os.makedirs(os.path.dirname(f"{root}/{name}"), exist_ok=True),
                         a.write_h5ad(f"{root}/{name}"))
    # breast
    blabs = ['malignant cell', 'cycling T cell', 'natural killer cell', 'macrophage',
             'fibroblast', 'exhausted T cell', 'capillary endothelial cell', 'memory B cell']
    W(cellxgene({"cell_type": blabs}, ["10x 3' v2", "10x 3' v3", "10x 5' v1"],
                {l: int(RNG.integers(60, 260)) for l in blabs}), REFERENCE_FILES["breast_raw"])
    # kidney (all observed clusters must be in the map)
    klabs = ['CD45- ccRCC CA9+', 'CD45- PAX8+ renal epithelium', 'CD8A+ Exhausted',
             'TAM HLAhi', 'CD14+ Monocyte', 'Ambiguous', 'CD4+ Proliferating', 'Mast']
    W(cellxgene({"author_cluster_name": klabs}, ["10x 5' v2"],
                {l: int(RNG.integers(60, 260)) for l in klabs},
                extra_obs={"tissue": lambda n: RNG.choice(["kidney", "blood", "lymph node"], n, p=[.7, .2, .1])}),
      REFERENCE_FILES["kidney_raw"])
    # colon (ClusterFull must contain all four cycling-T names)
    mlabs = ['EpiT', 'Epi', 'TCD4', 'TCD8', 'Macro', 'Fibro', 'Tgd', 'Granulo']
    prolif = ['cTNI09 (CD4+ Treg prolif)', 'cTNI16 (CD8+ CXCL13+ prolif)',
              'cTNI19 (gd-like T prolif)', 'cTNI21 (PLZF+ T prolif)']
    full = lambda l, i: prolif[i % 4] if (l in ('TCD4', 'TCD8', 'Tgd') and i % 7 == 0) else f"{l}_sub"
    W(cellxgene({"ClusterMidway": mlabs, "ClusterFull": full}, ["10x 3' v2", "10x 3' v3"],
                {l: int(RNG.integers(60, 260)) for l in mlabs}), REFERENCE_FILES["colon_raw"])
    # LuCA: counts in layers['count'], platform incl. Smart-seq2, an unmapped type
    llabs = ['Tumor cells LUAD', 'Macrophage alveolar', 'T cell CD4', 'T cell CD8 dividing',
             'Neutrophils', 'Fibroblast alveolar', 'Mesothelial', 'Alveolar cell type 2']
    n_per = {l: int(RNG.integers(60, 300)) for l in llabs}
    labs = [l for l in llabs for _ in range(n_per[l])]
    X = counts(labs, sorted(set(labs)))
    sym = list(GENES); sym[5] = "nan"; sym[20] = sym[21]
    luca = ad.AnnData(X=csr_matrix(np.log1p(X)),
                      obs=pd.DataFrame({"cell_type_tumor": labs,
                                        "platform": RNG.choice(["10x", "Drop-seq", "Smart-seq2", "BD"], len(labs)),
                                        "study": RNG.choice(["a", "b"], len(labs))},
                                       index=[f"l{i}" for i in range(len(labs))]),
                      var=pd.DataFrame({"feature_name": sym}, index=[f"ENSG{i:05d}" for i in range(len(GENES))]),
                      layers={"count": csr_matrix(X)})
    W(luca, REFERENCE_FILES["luca_raw"])
    # pancreas: counts in .X, symbols as var_names, null labels (NaN and 'nan')
    plabs = ['Acinar', 'Ductal', 'Alpha', 'Beta', 'Fibroblast', None, 'nan']
    labs = [l for l in plabs for _ in range(int(RNG.integers(40, 300)))]
    cls = sorted({str(l) for l in labs})
    W(ad.AnnData(X=csr_matrix(counts([str(l) for l in labs], cls)),
                 obs=pd.DataFrame({"cell_type_coarse": labs}, index=[f"p{i}" for i in range(len(labs))]),
                 var=pd.DataFrame(index=GENES)), REFERENCE_FILES["pancreas_raw"])
    # SPATCH coad + label maps
    majors = ['Epithelial', 'T cell', 'Myeloid', 'Fibroblast', 'Endothelial', 'Tprolif']
    labs = [l for l in majors for _ in range(int(RNG.integers(60, 200)))]
    sp = ad.AnnData(X=csr_matrix(counts(labs, majors)),
                    obs=pd.DataFrame({"major_annotation": pd.Categorical(labs)},
                                     index=[f"s{i}" for i in range(len(labs))]),
                    var=pd.DataFrame(index=GENES))
    W(sp, "spatch/coad/scrna.h5ad")
    json.dump({"Epithelial": "Tumor", "T cell": "CD8T", "Myeloid": "Macrophage",
               "Fibroblast": "Fibroblast", "Endothelial": "Endothelial", "Tprolif": "Tprolif"},
              open(f"{root}/spatch/harmonized_types.json", "w"))
    json.dump({"T cell": "Lymphoid", "Myeloid": "Myeloid", "Fibroblast": "Stromal",
               "Endothelial": "Stromal"}, open(f"{root}/spatch/cell_types.json", "w"))
    # public 10x cervical
    ctypes = ['SCC', 'T', 'Mac', 'Fib', 'Unknown']
    labs = [l for l in ctypes for _ in range(int(RNG.integers(60, 200)))]
    W(ad.AnnData(X=csr_matrix(counts(labs, ctypes)),
                 obs=pd.DataFrame({"cell_type": labs}, index=[f"x{i}" for i in range(len(labs))]),
                 var=pd.DataFrame(index=GENES)), "public_10x/cervical_scrna.h5ad")
    json.dump({"SCC": "Tumor", "T": "CD4T", "Mac": "Macrophage", "Fib": "Fibroblast",
               "Unknown": "Unknown"}, open(f"{root}/public_10x/harmonized_types.json", "w"))
