from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import data_utils as du

path = Path(__file__).resolve().parent / "data" / "thermal_history.npz"

with np.load(path, allow_pickle=False) as data:
    x_m = data["x_m"].copy()
    z_m = data["z_m"].copy()
    ages_ma = data["ages_ma"].copy()
    temperature_C = data["temperature_C"].copy()
    active = data["active"].copy()

k1 = 0
k2 = 12

figures_dir = ROOT / "figures" / "hw07"
figures_dir.mkdir(parents=True, exist_ok=True)

T_MIN = 17
T_MAX = 170

cmap = "viridis"

X, Z = np.meshgrid(x_m, z_m, indexing="xy")

def main():

    du.check_data( x_m, z_m, ages_ma,
        temperature_C, active,
        X, Z, k1, k2)

    du.analyze_epochs(k1, k2, ages_ma, active, temperature_C)

    all_points = du.print_control_points( k1, k2, ages_ma,
        x_m, z_m, active, temperature_C)

    du.make_comparison(all_points, k1, k2, ages_ma,
        X, Z, x_m, z_m,
        active, temperature_C,
        figures_dir, T_MIN, T_MAX, cmap)

    du.make_camera( all_points, k2, ages_ma,
        X, Z, x_m, z_m,
        active, temperature_C,
        figures_dir, T_MIN, T_MAX, cmap)

    du.make_mask_error(k2, x_m, z_m,
        X, Z, active, temperature_C,
        figures_dir, cmap)

    du.make_gif(   ages_ma, X, Z, x_m, z_m,
        active, temperature_C,
        figures_dir, T_MIN, T_MAX, cmap)

    print("\nВсе этапы успешно выполнены!")


if __name__ == "__main__":
    main()
