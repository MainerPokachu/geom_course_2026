import pandas as pd

import matplotlib.pyplot as plt

import numpy as np

def read_wells(path):
    data_frame = pd.read_csv(path)
    return data_frame

def read_layers(path):
    data_frame = pd.read_excel(path)
    return data_frame

def read_pumping_test(path):
    data_frame = pd.read_csv(path, sep="\t")
    return data_frame

def print_info(table):
    print(table.shape)
    print(table.columns)
    print(table.dtypes)
    print(table.head(), "\t")

def save_csv(path, table, output_file):
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_file, index=False)

def save_txt(path, table, output_file):
    path.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(table.to_string())

def save_xlsx(path, table, output_file):
    path.mkdir(parents=True, exist_ok=True)
    table.to_excel(output_file, index=True)

def print_matrix_info(matrix):
    print(matrix.ndim)
    print(matrix.shape)
    print(matrix.size)
    print(matrix.dtype)

class DatasetInfo:
    def __init__(self, name, table):
        self.name = name
        self.rows, self.columns = table.shape

    def describe(self):
        return f"{self.name}: {self.rows} строк, {self.columns} столбцов"

def plot_time(ax, time_h, boundary_pressure_mpa, well_pressure_mpa):
    ax.plot(
        time_h,
        boundary_pressure_mpa,
        marker="o",
        label="Давление на границе"
    )

    ax.plot(
        time_h,
        well_pressure_mpa,
        marker="s",
        label="Давление в скважине"
    )

    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Давление, МПа")
    ax.legend()
    ax.grid(True, alpha=0.3)

def plot_scatter(fig, ax, radius_m, observation_pressure_mpa):
    sc = ax.scatter(
        radius_m,
        observation_pressure_mpa,
        c=observation_pressure_mpa,
        cmap="viridis",
        s=60
    )

    ax.set_xlabel("Радиус, м")
    ax.set_ylabel("Давление, МПа")

    fig.colorbar(
        sc,
        ax=ax,
        label="Давление, МПа"
    )

def plot_bar(ax, well_id, observation_drop_mpa):
    ax.bar(
        well_id,
        observation_drop_mpa
    )

    ax.set_xlabel("Идентификатор скважины")
    ax.set_ylabel("Падение давления, МПа")
    ax.grid(axis="y", alpha=0.3)

def plot_boxplot(ax, pressure_data, labels):
    ax.boxplot(
        pressure_data,
        tick_labels=labels,
    )
    ax.set_ylabel("Давление, МПа")
    ax.grid(axis="y", alpha=0.3)

def plot_violin(ax, pressure_data, labels):
    ax.violinplot(
        pressure_data,
        showmedians=True
    )
    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Давление, МПа")
    ax.grid(axis="y", alpha=0.3)

def save_figure(fig, output_dir, name):
    fig.savefig(
        output_dir / f"{name}.png",
        dpi = 200,
        bbox_inches = "tight"
    )

    fig.savefig(
        output_dir / f"{name}.svg",
        bbox_inches = "tight"
    )

    plt.close(fig)

def save_viz_data(
    output_path,
    time_h,
    boundary_pressure_mpa,
    well_pressure_mpa,
    pressure_drop_mpa,
    well_id,
    radius_m,
    observation_pressure_mpa,
    observation_drop_mpa
):
    np.savez(
        output_path / "viz_data.npz",
        time_h=time_h,
        boundary_pressure_mpa=boundary_pressure_mpa,
        well_pressure_mpa=well_pressure_mpa,
        pressure_drop_mpa=pressure_drop_mpa,
        well_id=well_id,
        radius_m=radius_m,
        observation_pressure_mpa=observation_pressure_mpa,
        observation_drop_mpa=observation_drop_mpa
    )

def validate_viz_data(
    output_path,
    time_h,
    boundary_pressure_mpa,
    well_pressure_mpa,
    pressure_drop_mpa,
    well_id,
    radius_m,
    observation_pressure_mpa,
    observation_drop_mpa
):
    data_loaded = np.load(output_path / "viz_data.npz", allow_pickle=True)
    expected_keys = {
        "time_h",
        "boundary_pressure_mpa",
        "well_pressure_mpa",
        "pressure_drop_mpa",
        "well_id",
        "radius_m",
        "observation_pressure_mpa",
        "observation_drop_mpa",
    }

    assert set(data_loaded.files) == expected_keys
    original_data = {
        "time_h": time_h,
        "boundary_pressure_mpa": boundary_pressure_mpa,
        "well_pressure_mpa": well_pressure_mpa,
        "pressure_drop_mpa": pressure_drop_mpa,
        "well_id": well_id,
        "radius_m": radius_m,
        "observation_pressure_mpa": observation_pressure_mpa,
        "observation_drop_mpa": observation_drop_mpa,
    }

    for key, original in original_data.items():
        loaded = data_loaded[key]

        assert loaded.shape == original.shape, f"Неверная форма: {key}"
        assert np.array_equal(loaded, original), f"Значения не совпадают: {key}"

    data_loaded.close()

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

def read_tests(path):
    data_frame = pd.read_csv(path, sep="\t")
    return data_frame

def plot_pressure_over_time(table, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        table["time_h"],
        table["boundary_pressure_mpa"],
        marker = "o",
        color = "blue",
        label = "Давление на границе")
    
    ax.plot(
        table["time_h"],
        table["well_pressure_mpa"],
        marker = "o",
        color = "red",
        label = "Давление в скважине"
    )
    
    ax.set_title("Изменение давления во времени")
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Давление, МПа")
    ax.legend()
    ax.grid(alpha = 0.3)
    fig.tight_layout()
    
    min_index = table["well_pressure_mpa"].idxmin()
    min_time = table.loc[min_index, "time_h"]
    min_pressure = table.loc[min_index, "well_pressure_mpa"]
    
    ax.annotate(
        f"{min_pressure:.2f} МПа",
        xy = (min_time, min_pressure),
        xytext=(-25, 5),
        textcoords="offset points"
    )
    
    fig.savefig(
        output_dir / "pressure_over_time.png",
        dpi = 200,
        bbox_inches = "tight"
    )
    
    fig.savefig(
        output_dir / "pressure_over_time.svg",
        bbox_inches = "tight"
    )
    
    plt.close(fig)

def plot_pressure_by_radius(table, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        table["radius_m"],
        table["pressure_mpa"],
        linestyle = "none",
        marker = "o"
    )
    ax.set_xscale("log")
    ax.set_title("Давление в наблюдательных скважинах")
    ax.set_xlabel("Расстояние, м")
    ax.set_ylabel("Давление, МПа")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    
    fig.savefig(
            output_dir / "pressure_by_radius.png",
            dpi = 200,
            bbox_inches = "tight"
        )
        
    fig.savefig(
            output_dir / "pressure_by_radius.svg",
            bbox_inches = "tight"
        )
    
    plt.close(fig)
