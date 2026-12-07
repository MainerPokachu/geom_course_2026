import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = pathlib.Path(__file__).resolve().parents[2]
input_path = ROOT / "homeworks/hw04/field_data.npz"
required_figure = ROOT / "figures/hw04/pressure_maps.svg"
output_dir = ROOT / "figures/hw05"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = ROOT / "homeworks/hw05/pressure_long.csv"


def main():
    assert input_path.exists()
    assert required_figure.exists()
    assert required_figure.stat().st_size > 0

    data_loaded = np.load(input_path, allow_pickle=True)
    required_keys = {
        "time_h",
        "radius_m",
        "well_id",
        "pressure_field",
        "contour_levels",
    }

    assert set(data_loaded.files) == required_keys

    time_h = data_loaded["time_h"]
    radius_m = data_loaded["radius_m"]
    well_id = data_loaded["well_id"]
    pressure_field = data_loaded["pressure_field"]
    contour_levels = data_loaded["contour_levels"]

    assert time_h.shape == (13,)
    assert radius_m.shape == (7,)
    assert well_id.shape == (7,)
    assert pressure_field.shape == (13, 7)
    assert contour_levels.shape == (9,)
    assert np.all(np.diff(time_h) > 0)
    assert np.all(np.diff(radius_m) > 0)
    assert (radius_m > 0).all()

    data_loaded.close()

    time_grid, radius_grid = np.meshgrid(
        time_h,
        radius_m,
        indexing="ij"
    )
    time_index, radius_index = np.indices(
        pressure_field.shape
    )

    well_names_long = well_id[
        radius_index.reshape(-1)
    ]

    long_table = pd.DataFrame({
        "time_h": time_grid.reshape(-1),
        "radius_m": radius_grid.reshape(-1),
        "well_id": well_names_long,
        "pressure_mpa": pressure_field.reshape(-1),
    })

    assert long_table.shape == (91, 4)
    assert long_table["time_h"].nunique() == 13
    assert long_table["radius_m"].nunique() == 7
    assert not long_table.isna().any().any()

    long_table.to_csv(output_path, index=False)

    data_loaded = pd.read_csv(
        output_path,
        dtype={"well_id": str}
    )

    assert data_loaded.shape == (91, 4)
    assert data_loaded["time_h"].nunique() == 13
    assert data_loaded["radius_m"].nunique() == 7
    assert not data_loaded.isna().any().any()
    assert np.allclose(
        data_loaded["time_h"].to_numpy(),
        long_table["time_h"].to_numpy()
    )
    assert np.allclose(
        data_loaded["radius_m"].to_numpy(),
        long_table["radius_m"].to_numpy()
    )
    assert np.array_equal(
        data_loaded["well_id"].to_numpy(),
        long_table["well_id"].astype(str).to_numpy()
    )
    assert np.allclose(
        data_loaded["pressure_mpa"].to_numpy(),
        long_table["pressure_mpa"].to_numpy()
    )

    for frame_index in [0, 6, 12]:
        frame_table = data_loaded[
            np.isclose(data_loaded["time_h"], time_h[frame_index])
        ]

        assert frame_table.shape == (7, 4)
        assert np.allclose(
            frame_table["pressure_mpa"].to_numpy(),
            pressure_field[frame_index]
        )

    margin = 0.1
    y_min = pressure_field.min() - margin
    y_max = pressure_field.max() + margin

    fig, ax = plt.subplots(
        figsize=(8, 5),
        constrained_layout=True
    )

    line, = ax.plot(
        radius_m,
        pressure_field[0],
        marker="o"
    )

    title = ax.set_title(f"Давление при времени {time_h[0]:g} ч")
    ax.set_xlabel("Расстояние, м")
    ax.set_ylabel("Давление, МПа")
    ax.set_xscale("log")
    ax.set_xlim(radius_m.min(), radius_m.max())
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

    def update(frame_index):
        line.set_data(
            radius_m,
            pressure_field[frame_index]
        )
        title.set_text(
            f"Давление при времени {time_h[frame_index]:g} ч"
        )
        return line, title

    animation = FuncAnimation(
        fig,
        update,
        frames=13,
        interval=500
    )

    animation.save(
        output_dir / "pressure_animation.gif",
        writer=PillowWriter(fps=2)
    )

    plt.close(fig)

    assert (output_dir / "pressure_animation.gif").exists()
    assert (output_dir / "pressure_animation.gif").stat().st_size > 0

    print("Все проверки пройдены!")


if __name__ == "__main__":
    main()
