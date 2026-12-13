import pathlib
from src import data_utils as du
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
required_figures = [
    ROOT / "figures/hw02/pressure_over_time.svg",
    ROOT / "figures/hw02/pressure_by_radius.svg"
]
pumping_path = ROOT / "data/raw/hw01/pumping_test.txt"
wells_path = ROOT / "data/processed/hw01/wells_clean.csv"
output_dir = ROOT / "figures/hw03"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = ROOT / "homeworks/hw03"

def plot_pressure_overview(
    time_h,
    boundary_pressure_mpa,
    well_pressure_mpa,
    radius_m,
    observation_pressure_mpa,
    well_id,
    observation_drop_mpa
):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        constrained_layout=True
    )

    ax = axes[0, 0]
    du.plot_time(ax, time_h, boundary_pressure_mpa, well_pressure_mpa)
    ax.set_title("A. Давление во времени")

    ax = axes[0, 1]
    du.plot_scatter(fig, ax, radius_m, observation_pressure_mpa)
    ax.set_title("B. Давление по радиусу")

    ax = axes[1, 0]
    du.plot_bar(ax, well_id, observation_drop_mpa)
    ax.set_title("C. Падение давления по скважинам")

    ax = axes[1, 1]
    du.plot_boxplot(
        ax,
        [boundary_pressure_mpa, well_pressure_mpa],
        ["На границе", "В скважине"]
    )
    ax.set_title("D. Распределение давления")

    du.save_figure(fig, output_dir, "pressure_overview")

def plot_distributions(boundary_pressure_mpa, well_pressure_mpa):
    fig2, axes2 = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        constrained_layout=True
    )

    pressure_data = [
        boundary_pressure_mpa,
        well_pressure_mpa
    ]

    labels = [
        "Давление на границе",
        "Давление в скважине"
        ]

    du.plot_boxplot(axes2[0], pressure_data, labels)
    axes2[0].set_title("A. Boxplot")

    du.plot_violin(axes2[1], pressure_data, labels)
    axes2[1].set_title("B. Violin plot")

    du.save_figure(fig2, output_dir, "distributions")

def main():
    for path in required_figures:
        assert path.exists()
        assert path.stat().st_size > 0

    pumping_test = du.read_pumping_test(pumping_path)
    wells = du.read_wells(wells_path)

    assert pumping_test.shape == (13, 4)
    assert wells.shape[0] == 7
    assert not pumping_test.isna().any().any()
    assert not wells.isna().any().any()

    time_h = pumping_test["time_h"].to_numpy()
    boundary_pressure_mpa = pumping_test["boundary_pressure_mpa"].to_numpy()
    well_pressure_mpa = pumping_test["well_pressure_mpa"].to_numpy()

    well_id = wells["well_id"].to_numpy()
    radius_m = wells["radius_m"].to_numpy()
    observation_pressure_mpa = wells["pressure_mpa"].to_numpy()

    order = np.argsort(radius_m)
    well_id = well_id[order]
    radius_m = radius_m[order]
    observation_pressure_mpa = observation_pressure_mpa[order]

    pressure_drop_mpa = boundary_pressure_mpa - well_pressure_mpa
    observation_drop_mpa = 12.0 - observation_pressure_mpa

    plot_pressure_overview(
        time_h,
        boundary_pressure_mpa,
        well_pressure_mpa,
        radius_m,
        observation_pressure_mpa,
        well_id,
        observation_drop_mpa
    )

    plot_distributions(
        boundary_pressure_mpa,
        well_pressure_mpa
    )

    du.save_viz_data(
        output_path,
        time_h,
        boundary_pressure_mpa,
        well_pressure_mpa,
        pressure_drop_mpa,
        well_id,
        radius_m,
        observation_pressure_mpa,
        observation_drop_mpa
    )

    du.validate_viz_data(
        output_path,
        time_h,
        boundary_pressure_mpa,
        well_pressure_mpa,
        pressure_drop_mpa,
        well_id,
        radius_m,
        observation_pressure_mpa,
        observation_drop_mpa
    )

    print("Все проверки пройдены!")

if __name__ == "__main__":
    main()
