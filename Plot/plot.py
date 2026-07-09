import matplotlib.pyplot as plt

# ──────────────────────────────────────────────────────────────
# 1) Define your datasets and the 2D‐list for each approach.
datasets = ['Lung', 'Brain_Tumor_1', '11Tumor']

# For each approach, list of [error, features] in the same order as `datasets`
approaches_data = {
    'Original': [
        [0.095 ,3],   # Lung
        [0.141,17],   # Brain_Tumor_1
        [0.379,36.5],   # 11Tumor
    ],
    'FI_1 + BI_1 + FP_3': [
        [0.269	,34.6],
        [0.222	,58],
        [0.314	,70.6],
    ],
}
# ──────────────────────────────────────────────────────────────

# Extract errors and features per approach
union_err  = {app: [pair[0] for pair in dat] for app, dat in approaches_data.items()}
union_feat = {app: [pair[1] for pair in dat] for app, dat in approaches_data.items()}

x = range(len(datasets))
approaches = list(approaches_data.keys())

# Plot 1: Union Error
fig, ax = plt.subplots(figsize=(7,4))
for app in approaches:
    ax.plot(x, union_err[app], marker='o', label=app)
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.set_ylabel("Union Error")
ax.set_title("Union Error for FI_1 + BI_1 + FP_3 Variants")
ax.grid(True)
ax.legend(bbox_to_anchor=(1.02,1), loc="upper left")
plt.tight_layout()
plt.savefig("union_error.png", dpi=300)

# Plot 2: Union Feature Count
fig, ax = plt.subplots(figsize=(7,4))
for app in approaches:
    ax.plot(x, union_feat[app], marker='o', label=app)
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.set_ylabel("Union Feature Count")
ax.set_title("Union Feature Count for FI_1 + BI_1 + FP_3 Variants")
ax.grid(True)
ax.legend(bbox_to_anchor=(1.02,1), loc="upper left")
plt.tight_layout()
plt.savefig("union_features.png", dpi=300)

print("Done! Plots saved as union_error.png and union_features.png")
