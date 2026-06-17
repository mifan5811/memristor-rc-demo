try:
    import streamlit as st
    import streamlit.components.v1 as components
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "Streamlit is not installed. Use `& 'C:\\Anaconda\\python.exe' -m streamlit run app.py`, "
        "or run the static report with `& 'C:\\Anaconda\\python.exe' run_experiment.py`."
    ) from exc

from src.memristor_rc.experiments import SweepConfig, run_demo, run_sweeps
from src.memristor_rc.report import (
    EMAIL_SUMMARY,
    bar_chart_svg,
    confusion_matrix_svg,
    flow_svg,
    matrix_to_svg,
    series_to_svg,
    sweep_chart_svg,
)


st.set_page_config(
    page_title="Multi-Value Memristor RC Explorer",
    page_icon="RC",
    layout="wide",
)

st.title("Multi-Value Memristor Reservoir Computing Explorer")
st.caption(EMAIL_SUMMARY)

with st.sidebar:
    st.header("Experiment")
    task_name = st.selectbox("Task", ["mitbih208", "ecg5000", "synthetic_ecg", "synthetic_speech"], index=0)
    mask_levels = st.selectbox("Mask conductance levels", [2, 3, 4, 8], index=3)
    reservoir_size = st.slider("Reservoir nodes", 16, 160, 64, 16)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=7, step=1)

    st.header("Device behavior")
    mask_noise = st.slider("Nonvolatile mask noise", 0.0, 0.25, 0.03, 0.01)
    read_noise = st.slider("Reservoir read noise", 0.0, 0.20, 0.01, 0.005)
    memory_decay = st.slider("Volatile memory decay", 0.10, 0.95, 0.72, 0.01)

demo = run_demo(
    task_name=task_name,
    mask_levels=mask_levels,
    reservoir_size=reservoir_size,
    seed=int(seed),
    mask_noise=mask_noise,
    read_noise=read_noise,
    memory_decay=memory_decay,
)

metric_cols = st.columns(4)
metric_cols[0].metric("Accuracy", f"{demo['accuracy']:.1%}")
metric_cols[1].metric("Mask", demo["mask_label"])
metric_cols[2].metric("Reservoir nodes", demo["reservoir_size"])
metric_cols[3].metric("Data", "public" if demo["is_public_real_data"] else "fallback")

if not demo["is_public_real_data"]:
    st.warning(
        "data/ecg.dat was not found. The app is using a synthetic fallback. "
        "Run download_data.py to cache public ECG data under data/."
    )

st.subheader("Project flow")
components.html(flow_svg(width=1040, height=190), height=205)

left, right = st.columns([1.05, 1])
with left:
    st.subheader("Input temporal signal")
    components.html(series_to_svg(demo["sample_series"], width=720, height=220), height=235)
    st.subheader("Volatile reservoir state")
    components.html(matrix_to_svg(demo["sample_state"], width=720, height=300), height=315)

with right:
    st.subheader("Nonvolatile memristor mask")
    components.html(matrix_to_svg(demo["mask_preview"], width=620, height=260), height=275)
    st.subheader("Paper Connection")
    st.markdown(
        f"""
        - **Dataset:** {demo["dataset_source"]}
        - **Nonvolatile memristor:** stores binary / ternary / multi-value temporal masks.
        - **Volatile biomemristor:** provides nonlinear short-term memory as the reservoir.
        - **Readout:** only a lightweight ridge classifier is trained.
        """
    )

st.subheader("Three compact sweeps")
sweeps = run_sweeps(
    [
        SweepConfig("mask_levels", task_name=task_name, reservoir_size=reservoir_size, seed=int(seed)),
        SweepConfig("read_noise", task_name=task_name, reservoir_size=reservoir_size, seed=int(seed)),
        SweepConfig("reservoir_size", task_name=task_name, reservoir_size=reservoir_size, seed=int(seed)),
    ]
)
chart_cols = st.columns(3)
with chart_cols[0]:
    st.caption("(a) Mask-level recognition accuracy")
    components.html(bar_chart_svg(sweeps[sweeps["sweep"] == "mask_levels"], width=420, height=230), height=245)
with chart_cols[1]:
    st.caption("(b) Noise robustness")
    components.html(sweep_chart_svg(sweeps[sweeps["sweep"] == "read_noise"], "read noise", width=420, height=230), height=245)
with chart_cols[2]:
    st.caption("(c) Confusion matrix")
    components.html(confusion_matrix_svg(demo["confusion_matrix"], demo["class_names"], width=420, height=230), height=245)

st.subheader("Reservoir-size sweep")
components.html(
    sweep_chart_svg(sweeps[sweeps["sweep"] == "reservoir_size"], "reservoir size", width=720, height=230),
    height=245,
)
st.dataframe(sweeps, use_container_width=True, hide_index=True)
