import matplotlib.pyplot as plt
import numpy as np

def read_viz_data(input_path):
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

    return time_h, well_pressure_mpa, well_id, radius_m, observation_pressure_mpa

def calculate_pressure_field(well_pressure_mpa, observation_pressure_mpa):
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

    return pressure_field

def set_field_axes(ax, time_h, radius_m):
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Расстояние, м")
    ax.set_yscale("log")
    ax.set_xlim(time_h.min(), time_h.max())
    ax.set_ylim(radius_m.min(), radius_m.max())

def plot_pcolormesh(fig, ax, time_h, radius_m, field_for_plot, vmin, vmax):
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

    set_field_axes(ax, time_h, radius_m)

    fig.colorbar(
        mesh,
        ax=ax,
        label="Давление, МПа"
    )

def plot_contour(ax, time_h, radius_m, field_for_plot, levels):
    lines = ax.contour(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        colors="black",
        linewidths=0.6
    )
    ax.clabel(lines, fmt="%.2f")

def plot_contourf(fig, ax, time_h, radius_m, field_for_plot, levels, vmin, vmax):
    filled = ax.contourf(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax
    )

    plot_contour(ax, time_h, radius_m, field_for_plot, levels)
    set_field_axes(ax, time_h, radius_m)

    fig.colorbar(
        filled,
        ax=ax,
        label="Давление, МПа"
    )

def save_figure(fig, output_dir, name):
    fig.savefig(
        output_dir / f"{name}.png",
        dpi=200,
        bbox_inches="tight"
    )

    fig.savefig(
        output_dir / f"{name}.svg",
        bbox_inches="tight"
    )

    plt.close(fig)

def save_field_data(output_path, time_h, radius_m, well_id, pressure_field, levels):
    np.savez(
        output_path,
        time_h=time_h,
        radius_m=radius_m,
        well_id=well_id,
        pressure_field=pressure_field,
        contour_levels=levels
    )

def validate_field_data(output_path, time_h, radius_m, well_id, pressure_field, levels):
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
