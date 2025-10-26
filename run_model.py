# run_model.py
import os
import time
import argparse
import numpy as np
from ggot_model import GGOT
from gaussian_graphical_model import load_mat_data
from visualization import plot_gwd_curve, plot_lwd_heatmap

# ======================================================
# Argument parser
# ======================================================
parser = argparse.ArgumentParser(description="GGOT: Gaussian Graphical Optimal Transport")

parser.add_argument('-d', '--dataset', type=str, default='dataset.mat',
                    help='Nom du fichier .mat dans le dossier data/')
parser.add_argument('-p', '--ppi', type=str, default='ppi_matrix.csv',
                    help='Nom du fichier PPI dans le dossier data/')
parser.add_argument('--trigger_molecules', type=int, default=200,
                    help='Nombre de molécules déclencheuses à extraire (top-k)')
parser.add_argument('--no_ppi', action='store_true',
                    help='Désactive l’intégration PPI (mode ablation)')
parser.add_argument('--save', action='store_true',
                    help='Sauvegarde le résultat dans ./result/')
parser.add_argument('--plot', action='store_true',
                    help='Affiche les graphes GWD et LWD')

args = parser.parse_args()

# ======================================================
# Main pipeline
# ======================================================
if __name__ == '__main__':
    time_start = time.time()
    os.makedirs("result", exist_ok=True)

    dataset_path = os.path.join("data", args.dataset)
    ppi_path = None if args.no_ppi else os.path.join("data", args.ppi)

    print(f"\n=== GGOT analysis on dataset: {args.dataset} ===")
    print(f"Using PPI: {not args.no_ppi}\n")

    # Chargement et entraînement du modèle
    ggot = GGOT(mat_path=dataset_path, ppi_path=ppi_path)
    ggot.fit()

    # Résumé des résultats
    report = ggot.report()
    tipping = report['tipping_point']
    print(f"🧠 Tipping point détecté : Stage {tipping}")
    print(f"🔝 Top {args.trigger_molecules} trigger molecules :")
    print(report['top_triggers_indices'][:args.trigger_molecules])

    # Sauvegarde
    if args.save:
        save_path = os.path.join("result", f"{args.dataset}_result.npy")
        np.save(save_path, report)
        print(f"\nRésultats sauvegardés dans : {save_path}")

    # Visualisations
    if args.plot:
        gwd_dict = report['gwd_scores']
        plot_gwd_curve(gwd_dict)
        lwd = ggot.lwd_by_stage[tipping]
        plot_lwd_heatmap(lwd, top_k=args.trigger_molecules)

    time_end = time.time()
    print(f"\nTotal duration: {int((time_end - time_start) / 60)} minutes\n")
