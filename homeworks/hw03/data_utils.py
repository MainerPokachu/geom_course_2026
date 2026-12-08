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
