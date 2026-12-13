import pandas as pd

import matplotlib.pyplot as plt

import numpy as np

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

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

def check_data( x_m, z_m, ages_ma,
        temperature_C, active,
        X, Z, k1, k2):

    assert np.all(np.diff(x_m) > 0), "x_m не возрастает строго"
    assert np.all(np.diff(z_m) > 0), "z_m не возрастает строго"
    assert np.all(np.diff(ages_ma) < 0), "Возраст не убывает строго"

    assert x_m.shape == (46,)
    assert z_m.shape == (112,)
    assert ages_ma.shape == (18,)

    assert temperature_C.shape == (18, 112, 46)
    assert active.shape == (18, 112, 46)

    assert np.all(np.isin(active, [0, 1]))

    assert np.all(np.isfinite(temperature_C[active == 1]))
    assert np.all(np.isnan(temperature_C[active == 0]))

    assert X.shape == (112, 46)
    assert Z.shape == (112, 46)

    assert X.shape == temperature_C[0].shape
    assert Z.shape == temperature_C[0].shape

    assert X[0, 0] == x_m[0]
    assert Z[0, 0] == z_m[0]

    assert X[20, 10] == x_m[10]
    assert Z[20, 10] == z_m[20]

    assert 0 <= k1 < len(ages_ma)
    assert 0 <= k2 < len(ages_ma)
    assert k1 != k2

    assert k1 not in (0, 17) or k2 not in (0, 17), \
        "Нужна хотя бы одна промежуточная эпоха"

    print("Все проверки успешно пройдены!")
    
def analyze_epochs(k1, k2, ages_ma, active, temperature_C):

    for k in [k1, k2]:

        T = temperature_C[k][active[k] == 1]

        print(f"\nЭпоха: {ages_ma[k]} Ma")
        print("Индекс:", k)
        print("Количество активных ячеек:", len(T))
        print("Минимальная температура:", np.min(T))
        print("Максимальная температура:", np.max(T))
        
def find_control_points(k, z_m, x_m, active, temperature_C):

    mask = active[k] == 1

    active_rows = np.where(np.any(mask, axis=1))[0]

    j_A = active_rows[0]

    middle_z = (z_m[active_rows[0]] + z_m[active_rows[-1]]) / 2

    j_B = active_rows[np.argmin(np.abs(z_m[active_rows] - middle_z))]

    j_C = active_rows[-1]

    points = {}

    for name, j in [("A", j_A), ("B", j_B), ("C", j_C)]:

        active_columns = np.where(mask[j])[0]
        i = active_columns[0]

        points[name] = {
            "k": k,
            "j": j,
            "i": i,
            "x": x_m[i],
            "z": z_m[j],
            "T": temperature_C[k, j, i]
        }

    return points

def print_control_points(k1, k2, ages_ma,
        x_m, z_m, active, temperature_C):

    all_points = {}

    for k in [k1, k2]:

        points = find_control_points(k, z_m, x_m, active, temperature_C)
        all_points[k] = points

        print(f"\nКонтрольные точки эпохи {ages_ma[k]} Ma:")

        for name, p in points.items():

            print(
                f"{name}: "
                f"k={p['k']}, "
                f"j={p['j']}, "
                f"i={p['i']}, "
                f"x={p['x']}, "
                f"z={p['z']}, "
                f"T={p['T']:.2f}"
            )

    return all_points

def get_temperature(k, active, temperature_C):

    return np.where(
        active[k] == 1,
        temperature_C[k],
        np.nan
    )
    

def draw_points_2d(ax, points):

    for name, p in points.items():

        ax.scatter(
            p["x"], p["z"],
            color="red",
            edgecolors="white",
            s=45,
            zorder=5
        )

        ax.annotate(
            name,
            (p["x"], p["z"]),
            xytext=(5, -8),
            textcoords="offset points",
            color="red"
        )
        
def draw_points_3d(ax, points):

    for name, p in points.items():

        ax.scatter(
            p["x"], p["z"], p["T"],
            color="red",
            edgecolors="white",
            s=45,
            depthshade=False
        )

        ax.text(
            p["x"], p["z"], p["T"],
            name,
            color="red"
        )

def make_comparison(all_points, k1, k2, ages_ma,
        X, Z, x_m, z_m,
        active, temperature_C,
        figures_dir, T_MIN, T_MAX, cmap):

    fig = plt.figure(figsize=(18, 11), layout="constrained")

    epochs = [k1, k2]

    for row, k in enumerate(epochs):

        T = get_temperature(k, active, temperature_C)
        points = all_points[k]

        ax1 = fig.add_subplot(2, 3, row * 3 + 1)

        image = ax1.pcolormesh(
            X, Z, T,
            shading="nearest",
            cmap=cmap,
            vmin=T_MIN,
            vmax=T_MAX
        )

        draw_points_2d(ax1, points)

        ax1.set_title(f"Карта температур: {ages_ma[k]} Ma")
        ax1.set_xlabel("x, m")
        ax1.set_ylabel("z, m")
        ax1.set_aspect("equal")
        ax1.invert_yaxis()


        ax2 = fig.add_subplot(2, 3, row * 3 + 2, projection="3d")

        surface = ax2.plot_surface(
            X, Z, T,
            cmap=cmap,
            vmin=T_MIN,
            vmax=T_MAX,
            rcount=len(z_m),
            ccount=len(x_m)
        )

        draw_points_3d(ax2, points)

        ax2.set_title(f"Поверхность: {ages_ma[k]} Ma")
        ax2.set_xlabel("x, m")
        ax2.set_ylabel("z, m")
        ax2.set_zlabel("Temperature, °C")

        ax2.set_xlim(x_m.min(), x_m.max())
        ax2.set_ylim(z_m.min(), z_m.max())
        ax2.set_zlim(T_MIN, T_MAX)

        ax2.view_init(elev=25, azim=-60)
        ax2.set_box_aspect((2, 1, 1))
        ax2.yaxis.set_major_locator(MaxNLocator(5))


        ax3 = fig.add_subplot(2, 3, row * 3 + 3, projection="3d")

        ax3.plot_wireframe(
            X, Z, T,
            rstride=1,
            cstride=1
        )

        ax3.set_title(f"Каркас: {ages_ma[k]} Ma")
        ax3.set_xlabel("x, m")
        ax3.set_ylabel("z, m")
        ax3.set_zlabel("Temperature, °C")

        ax3.set_xlim(x_m.min(), x_m.max())
        ax3.set_ylim(z_m.min(), z_m.max())
        ax3.set_zlim(T_MIN, T_MAX)

        ax3.view_init(elev=25, azim=-60)
        ax3.set_box_aspect((2, 1, 1))
        ax3.yaxis.set_major_locator(MaxNLocator(5))

    fig.colorbar(surface, ax=fig.axes, shrink=0.8, label="Temperature, °C")

    fig.savefig(figures_dir / "comparison.png", dpi=200)
    fig.savefig(figures_dir / "comparison.svg")

    plt.close(fig)

    print("\nСохранены comparison.png и comparison.svg")
    
def make_camera( all_points, k2, ages_ma,
        X, Z, x_m, z_m,
        active, temperature_C,
        figures_dir, T_MIN, T_MAX, cmap):

    k = k2

    T = get_temperature(k, active, temperature_C)
    points = all_points[k]

    fig = plt.figure(figsize=(14, 7), layout="constrained")

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    for ax in [ax1, ax2]:

        surface = ax.plot_surface(
            X, Z, T,
            cmap=cmap,
            vmin=T_MIN,
            vmax=T_MAX,
            rcount=len(z_m),
            ccount=len(x_m)
        )

        draw_points_3d(ax, points)

        ax.set_xlim(x_m.min(), x_m.max())
        ax.set_ylim(z_m.min(), z_m.max())
        ax.set_zlim(T_MIN, T_MAX)

        ax.set_xlabel("x, m")
        ax.set_ylabel("z, m")
        ax.set_zlabel("Temperature, °C")

        ax.set_box_aspect((2, 1, 1))
        ax.yaxis.set_major_locator(MaxNLocator(5))

    ax1.view_init(elev=20, azim=-60)
    ax1.set_title("Камера 1")

    ax2.view_init(elev=65, azim=30)
    ax2.set_title("Камера 2")

    fig.colorbar(
        surface,
        ax=[ax1, ax2],
        shrink=0.6,
        label="Temperature, °C"
    )

    fig.suptitle(f"Сравнение ракурсов: {ages_ma[k]} Ma")

    fig.savefig(figures_dir / "camera.png", dpi=200)

    plt.close(fig)

    print("Сохранён camera.png")
    
def make_mask_error(k2, x_m, z_m,
        X, Z, active, temperature_C,
        figures_dir, cmap):

    k = k2

    T_correct = get_temperature(k, active, temperature_C)

    T_wrong = np.where(
        active[k] == 1,
        temperature_C[k],
        0
    )

    j, i = np.argwhere(active[k] == 0)[0]

    print("\nНеактивная ячейка:")
    print("j =", j)
    print("i =", i)
    print("x =", x_m[i])
    print("z =", z_m[j])
    print("Исходное значение:", temperature_C[k, j, i])
    print("После подстановки:", T_wrong[j, i])

    fig = plt.figure(figsize=(14, 7), layout="constrained")

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    surface1 = ax1.plot_surface(
        X, Z, T_correct,
        cmap=cmap,
        vmin=0,
        vmax=170,
        rcount=len(z_m),
        ccount=len(x_m)
    )

    surface2 = ax2.plot_surface(
        X, Z, T_wrong,
        cmap=cmap,
        vmin=0,
        vmax=170,
        rcount=len(z_m),
        ccount=len(x_m)
    )

    for ax in [ax1, ax2]:

        ax.set_xlim(x_m.min(), x_m.max())
        ax.set_ylim(z_m.min(), z_m.max())
        ax.set_zlim(0, 170)

        ax.set_xlabel("x, m")
        ax.set_ylabel("z, m")
        ax.set_zlabel("Temperature, °C")

        ax.view_init(elev=25, azim=-60)
        ax.set_box_aspect((2, 1, 1))
        ax.yaxis.set_major_locator(MaxNLocator(5))

    ax1.set_title("Правильный вариант: NaN")
    ax2.set_title("Ошибочный вариант: вне области T = 0")

    fig.colorbar(
        surface2,
        ax=[ax1, ax2],
        shrink=0.6,
        label="Temperature, °C"
    )

    fig.savefig(figures_dir / "mask_error.png", dpi=200)

    plt.close(fig)

    print("Сохранён mask_error.png")

    return j, i


def make_gif(ages_ma, X, Z, x_m, z_m,
        active, temperature_C,
        figures_dir, T_MIN, T_MAX, cmap):

    fig = plt.figure(figsize=(10, 7), layout="constrained")

    ax = fig.add_subplot(111, projection="3d")

    sm = ScalarMappable(norm=Normalize(vmin=T_MIN, vmax=T_MAX), cmap=cmap)
    fig.colorbar(sm, ax=ax, shrink=0.6, label="Temperature, °C")

    def update(k):

        ax.clear()

        T = get_temperature(k, active, temperature_C)

        ax.plot_surface(
            X, Z, T,
            cmap=cmap,
            vmin=T_MIN,
            vmax=T_MAX,
            rcount=len(z_m),
            ccount=len(x_m)
        )

        ax.set_title(f"Temperature field: {ages_ma[k]} Ma")

        ax.set_xlabel("x, m")
        ax.set_ylabel("z, m")
        ax.set_zlabel("Temperature, °C")

        ax.set_xlim(x_m.min(), x_m.max())
        ax.set_ylim(z_m.min(), z_m.max())
        ax.set_zlim(T_MIN, T_MAX)

        ax.view_init(elev=25, azim=-60)
        ax.set_box_aspect((2, 1, 1))
        ax.yaxis.set_major_locator(MaxNLocator(5))

    animation = FuncAnimation(
        fig,
        update,
        frames=range(len(ages_ma)),
        interval=500
    )

    animation.save(
        figures_dir / "thermal_history.gif",
        writer=PillowWriter(fps=2)
    )

    plt.close(fig)

    print("Сохранён thermal_history.gif")
