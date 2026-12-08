import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

def read_field_data(input_path):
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

    return time_h, radius_m, well_id, pressure_field

def validate_long_table(long_table):
    assert long_table.shape == (91, 4)
    assert long_table["time_h"].nunique() == 13
    assert long_table["radius_m"].nunique() == 7
    assert not long_table.isna().any().any()

def create_long_table(time_h, radius_m, well_id, pressure_field):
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

    validate_long_table(long_table)

    return long_table

def save_csv(output_path, long_table):
    long_table.to_csv(output_path, index=False)

def validate_csv(output_path, long_table, time_h, pressure_field):
    data_loaded = pd.read_csv(
        output_path,
        dtype={"well_id": str}
    )

    validate_long_table(data_loaded)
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

    validate_frames(data_loaded, time_h, pressure_field)

def validate_frames(data_loaded, time_h, pressure_field):
    for frame_index in [0, 6, 12]:
        frame_table = data_loaded[
            np.isclose(data_loaded["time_h"], time_h[frame_index])
        ]

        assert frame_table.shape == (7, 4)
        assert np.allclose(
            frame_table["pressure_mpa"].to_numpy(),
            pressure_field[frame_index]
        )

def create_animation(time_h, radius_m, pressure_field, output_dir):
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
