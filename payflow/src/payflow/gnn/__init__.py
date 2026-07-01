"""GraphSAGE GNN for fund-flow fraud detection.

Inductive GraphSAGE: learns aggregation weights that generalize to UNSEEN
nodes — critical for live fraud, where new accounts appear constantly. A
transductive model (GCN) can only score nodes present during training; SAGE
scores any node by aggregating its neighbourhood, so it deploys to production.

Architecture (configurable, see gnn/model.py):
    SAGEConv(in) -> hidden -> hidden -> ... -> fraud-logit
    mean aggregation, dropout between layers, LeakyReLU.

Training (gnn/train.py): cross-entropy with class weights (fraud is ~3%),
inductive node masks from build_pyg, early stopping on val PR-AUC.

Evaluation (gnn/evaluate.py): PR-AUC (primary — right metric for rare fraud),
ROC-AUC, precision@k, recall, per-pattern breakdown.
"""
