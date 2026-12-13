import pathlib
from src import data_utils as du
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
input_path = ROOT / "homeworks/hw03/viz_data.npz"
output_dir = ROOT / "figures/hw04"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = ROOT / "homeworks/hw04/field_data.npz"


def plot_pressure_maps(time_h, radius_m, field_for_plot, levels, vmin, vmax):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        constrained_layout=True
    )

    du.plot_pcolormesh(
        fig, axes[0], time_h, radius_m, field_for_plot, vmin, vmax
    )
    axes[0].set_title("A. Тепловая карта по ячейкам")

    du.plot_contourf(
        fig, axes[1], time_h, radius_m, field_for_plot, levels, vmin, vmax
    )
    axes[1].set_title("B. Заливка по уровням и изолинии")

    du.save_figure(fig, output_dir, "pressure_maps")


def plot_pressure_isolines(time_h, radius_m, field_for_plot, levels):
    fig2, ax = plt.subplots(
        figsize=(8, 5),
        constrained_layout=True
    )

    du.plot_contour(ax, time_h, radius_m, field_for_plot, levels)
    ax.set_title("Изолинии давления")
    du.set_field_axes(ax, time_h, radius_m)
    ax.grid(True, alpha=0.3)

    du.save_figure(fig2, output_dir, "pressure_isolines")


def main():
    time_h, well_pressure_mpa, well_id, radius_m, observation_pressure_mpa = (
        du.read_viz_data(input_path)
    )

    pressure_field = du.calculate_pressure_field(
        well_pressure_mpa,
        observation_pressure_mpa
    )

    field_for_plot = pressure_field.T
    assert field_for_plot.shape == (7, 13)

    vmin = pressure_field.min()
    vmax = pressure_field.max()
    levels = np.linspace(vmin, vmax, 9)

    plot_pressure_maps(
        time_h, radius_m, field_for_plot, levels, vmin, vmax
    )

    plot_pressure_isolines(
        time_h, radius_m, field_for_plot, levels
    )

    du.save_field_data(
        output_path, time_h, radius_m, well_id, pressure_field, levels
    )

    du.validate_field_data(
        output_path, time_h, radius_m, well_id, pressure_field, levels
    )

    print("Все проверки пройдены!")


if __name__ == "__main__":
    main()
