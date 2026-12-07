import pathlib
import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html, Input, Output

ROOT = pathlib.Path(__file__).resolve().parents[2]
input_path = ROOT / "homeworks/hw05/pressure_long.csv"

long_table = pd.read_csv(
    input_path,
    dtype={"well_id": str}
)

assert long_table.shape == (91, 4)
assert long_table["time_h"].nunique() == 13
assert long_table["radius_m"].nunique() == 7
assert not long_table.isna().any().any()
assert (long_table["radius_m"] > 0).all()

time_h = sorted(long_table["time_h"].unique())
margin = 0.1
y_min = long_table["pressure_mpa"].min() - margin
y_max = long_table["pressure_mpa"].max() + margin

app = Dash(__name__)

app.layout = html.Div([
    html.H1("Давление по расстоянию"),
    dcc.Slider(
        min=0,
        max=12,
        step=1,
        value=0,
        marks={i: f"{time_h[i]:g}" for i in range(13)},
        id="time-slider"
    ),
    dcc.Graph(id="pressure-graph")
])


@app.callback(
    Output("pressure-graph", "figure"),
    Input("time-slider", "value")
)
def update_graph(frame_index):
    selected_time = time_h[frame_index]
    frame_table = long_table[
        long_table["time_h"] == selected_time
    ].sort_values("radius_m")

    assert frame_table.shape == (7, 4)

    fig = px.line(
        frame_table,
        x="radius_m",
        y="pressure_mpa",
        markers=True,
        log_x=True,
        title=f"Давление при времени {selected_time:g} ч",
        labels={
            "radius_m": "Расстояние, м",
            "pressure_mpa": "Давление, МПа"
        }
    )

    fig.update_yaxes(range=[y_min, y_max])
    return fig


if __name__ == "__main__":
    app.run(debug=True)
