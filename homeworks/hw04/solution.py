import pathlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
input_path = ROOT / "homeworks/hw03/viz_data.npz"
output_dir = ROOT / "figures/hw04"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = ROOT / "homeworks/hw04/field_data.npz"


def main():
    assert input_path.exists()

    data_loaded = np.load(input_path, allow_pickle=True)
    required_keys = {
        "time_h",
        "boundary_pressure_mpa",
        "well_pressure_mpa",
        "pressure_drop_mpa",
        "well_id",
        "radius_m",
        "observation_pressure_mpa",
        "observation_drop_mpa",
    }

    assert set(data_loaded.files) == required_keys

    time_h = data_loaded["time_h"]
    well_pressure_mpa = data_loaded["well_pressure_mpa"]
    well_id = data_loaded["well_id"]
    radius_m = data_loaded["radius_m"]
    observation_pressure_mpa = data_loaded["observation_pressure_mpa"]

    assert time_h.shape == (13,)
    assert well_pressure_mpa.shape == (13,)
    assert well_id.shape == (7,)
    assert radius_m.shape == (7,)
    assert observation_pressure_mpa.shape == (7,)
    assert np.all(np.diff(time_h) > 0)
    assert np.all(np.diff(radius_m) > 0)
    assert (radius_m > 0).all()

    data_loaded.close()

    time_component = well_pressure_mpa - well_pressure_mpa[0]
    radius_component = (
        observation_pressure_mpa
        - observation_pressure_mpa[0]
    )

    pressure_field = (
        well_pressure_mpa[0]
        + time_component[:, np.newaxis]
        + radius_component[np.newaxis, :]
    )
    assert pressure_field.shape == (13, 7)

    field_for_plot = pressure_field.T
    assert field_for_plot.shape == (7, 13)

    vmin = pressure_field.min()
    vmax = pressure_field.max()
    levels = np.linspace(vmin, vmax, 9)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        constrained_layout=True
    )

    ax = axes[0]

    mesh = ax.pcolormesh(
        time_h,
        radius_m,
        field_for_plot,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        edgecolors="black",
        linewidth=0.3
    )

    ax.set_title("A. Тепловая карта по ячейкам")
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Расстояние, м")
    ax.set_yscale("log")
    ax.set_xlim(time_h.min(), time_h.max())
    ax.set_ylim(radius_m.min(), radius_m.max())

    fig.colorbar(
        mesh,
        ax=ax,
        label="Давление, МПа"
    )

    ax = axes[1]

    filled = ax.contourf(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax
    )

    lines = ax.contour(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        colors="black",
        linewidths=0.6
    )

    ax.clabel(lines, fmt="%.2f")
    ax.set_title("B. Заливка по уровням и изолинии")
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Расстояние, м")
    ax.set_yscale("log")
    ax.set_xlim(time_h.min(), time_h.max())
    ax.set_ylim(radius_m.min(), radius_m.max())

    fig.colorbar(
        filled,
        ax=ax,
        label="Давление, МПа"
    )

    fig.savefig(
        output_dir / "pressure_maps.png",
        dpi=200,
        bbox_inches="tight"
    )

    fig.savefig(
        output_dir / "pressure_maps.svg",
        bbox_inches="tight"
    )

    plt.close(fig)

    fig2, ax = plt.subplots(
        figsize=(8, 5),
        constrained_layout=True
    )

    lines = ax.contour(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        colors="black",
        linewidths=0.6
    )

    ax.clabel(lines, fmt="%.2f")
    ax.set_title("Изолинии давления")
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Расстояние, м")
    ax.set_yscale("log")
    ax.set_xlim(time_h.min(), time_h.max())
    ax.set_ylim(radius_m.min(), radius_m.max())
    ax.grid(True, alpha=0.3)

    fig2.savefig(
        output_dir / "pressure_isolines.png",
        dpi=200,
        bbox_inches="tight"
    )

    fig2.savefig(
        output_dir / "pressure_isolines.svg",
        bbox_inches="tight"
    )

    plt.close(fig2)

    np.savez(
        output_path,
        time_h=time_h,
        radius_m=radius_m,
        well_id=well_id,
        pressure_field=pressure_field,
        contour_levels=levels
    )

    data_loaded = np.load(output_path, allow_pickle=True)
    expected_keys = {
        "time_h",
        "radius_m",
        "well_id",
        "pressure_field",
        "contour_levels",
    }

    assert set(data_loaded.files) == expected_keys

    original_data = {
        "time_h": time_h,
        "radius_m": radius_m,
        "well_id": well_id,
        "pressure_field": pressure_field,
        "contour_levels": levels,
    }

    for key, original in original_data.items():
        loaded = data_loaded[key]

        assert loaded.shape == original.shape, f"Неверная форма: {key}"
        assert np.array_equal(loaded, original), f"Значения не совпадают: {key}"

    data_loaded.close()

    print("Все проверки пройдены!")


if __name__ == "__main__":
    main()
