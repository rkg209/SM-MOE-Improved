import matplotlib.pyplot as plt

# ──────────────────────────────────────────────────────────────
# 1) List of all 11 dataset names, in the order your results appear.
datasets = [
    'LUNG','GLIOMA','Leukemia_1','DLBCL','9Tumor','Brain_Tumor_1','CARCINOM','Brain_Tumor_2',
    'Leukemia_3','CLL_SUB_111','11_Tumor'
    
]

# 2) For each method, supply two lists of length 11:
#    [avg_error on 9Tumor, avg_error on 11_Tumor, ... , avg_error on LUNG]
#    [avg_feats on 9Tumor, avg_feats on 11_Tumor, ... , avg_feats on LUNG]
results = {
    'ElasticNet': {
        'err':   [0.174, 0.4, 0.178, 0.416, 0.555, 0.22, 0.296, 0.4, 0.17, 0.209, 0.37],
        'feats': [132,   22,   28.3,   54,   81.3,   45.6,   62.6,   117,   53.6,   77.3,   161.3]
    },
    'Random_Forest': {
        'err':   [0.158, 0.4, 0.303, 0.125, 0.555, 0.222, 0.296, 0.4, 0.22, 0.202, 0.333],
        'feats': [711.3,   70,   37,   98.3,   160.6,   61.6,   394,   139.3,   681,   35.3,   818]
    },
    'SM-MOEA': {
        'err':   [0.217, 0.4, 0.269, 0.219, 0.55, 0.164, 0.411, 0.4, 0.443, 0.34, 0.414],
        'feats': [9.8,   8.8,   21.9,   11.47,   38.5,   20.9,   44,   39.3,   41.5,   63.7,   141.4]
    }
}
# ──────────────────────────────────────────────────────────────


x = range(len(datasets))
methods = list(results.keys())

# Plot 1: Average Error
plt.figure(figsize=(10,4))
for m in methods:
    plt.plot(x, results[m]['err'], marker='o', label=m)
plt.xticks(x, datasets, rotation=45)
plt.ylabel("Average Error")
plt.title("Comparative Avg. Error Across 3 Methods")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(bbox_to_anchor=(1.02,1), loc='upper left')
plt.tight_layout()
plt.savefig("compare_avg_error.png", dpi=300)
plt.show()

# Plot 2: Average Number of Features
plt.figure(figsize=(10,4))
for m in methods:
    plt.plot(x, results[m]['feats'], marker='o', label=m)
plt.xticks(x, datasets, rotation=45)
plt.ylabel("Average # of Features")
plt.title("Comparative Avg. Feature Count Across 3 Methods")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(bbox_to_anchor=(1.02,1), loc='upper left')
plt.tight_layout()
plt.savefig("compare_avg_features.png", dpi=300)
plt.show()

print("Plots saved as compare_avg_error.png and compare_avg_features.png")
