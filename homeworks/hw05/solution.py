import pathlib
import animation_utils as au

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

    time_h, radius_m, well_id, pressure_field = au.read_field_data(input_path)

    long_table = au.create_long_table(
        time_h,
        radius_m,
        well_id,
        pressure_field
    )

    au.save_csv(output_path, long_table)

    au.validate_csv(
        output_path,
        long_table,
        time_h,
        pressure_field
    )

    au.create_animation(
        time_h,
        radius_m,
        pressure_field,
        output_dir
    )

    print("Все проверки пройдены!")


if __name__ == "__main__":
    main()
