"""Streamlit dashboard for House Price Prediction
Interactive dashboard with metallic robo theme, retrain option, and model download.
"""
import streamlit as st
import os
import sys
import subprocess
import time
import pandas as pd

st.set_page_config(page_title="House Price Dashboard", layout="wide")

# --- Metallic robo CSS ---
METALLIC_CSS = """
<style>
:root{--metal-1:#0f1724;--metal-2:#22303f;--accent:#6BE1FF;--accent2:#9EE493;--panel:#1b2430}
body {background: linear-gradient(135deg,var(--metal-1),var(--metal-2)); color: #e6eef6}
section.main > div {background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));}
.stButton>button{background:linear-gradient(90deg,var(--accent),var(--accent2));color:#051018;border:none}
.stDownloadButton>button{background:linear-gradient(90deg,var(--accent2),#c7f7ff);color:#051018;border:none}
.block-container{padding:1rem 2rem}
.card{background:linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.015));border-radius:8px;padding:12px}
.small-muted{color:#9fb3c8;font-size:12px}
</style>
"""

st.markdown(METALLIC_CSS, unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("# ⚙️ Controls")
if 'last_run' not in st.session_state:
    st.session_state['last_run'] = None

run_button = st.sidebar.button("Train / Retrain Model")
show_plots = st.sidebar.checkbox("Show Plots", value=True)
show_metrics = st.sidebar.checkbox("Show Metrics", value=True)

# Utility functions
PROJECT_ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'best_model.pkl')
RESULTS_CSV = os.path.join(PROJECT_ROOT, 'outputs', 'results.csv')
PLOTS_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'plots')


def run_training():
    """Run the main pipeline to (re)train and regenerate outputs."""
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'main.py')]
    env = os.environ.copy()
    # Ensure subprocess uses UTF-8 for stdout/stderr to avoid Windows encoding errors
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    with st.spinner('Training model (this may take a minute)...'):
        try:
            # Capture binary output and decode manually to avoid encoding issues on Windows
            proc = subprocess.run(cmd, capture_output=True, check=True, env=env)
            st.session_state['last_run'] = time.strftime('%Y-%m-%d %H:%M:%S')
            st.success('Training completed')
            stdout_bytes = proc.stdout or b''
            out_text = stdout_bytes.decode('utf-8', errors='replace')
            st.code(out_text[-1000:])
        except subprocess.CalledProcessError as e:
            st.error('Training failed — see logs below')
            # e.output / e.stdout may be bytes or None depending on Python version
            out_b = getattr(e, 'output', None) or getattr(e, 'stdout', None) or b''
            err_b = getattr(e, 'stderr', None) or b''
            try:
                out_text = out_b.decode('utf-8', errors='replace') if isinstance(out_b, (bytes, bytearray)) else str(out_b)
            except Exception:
                out_text = 'Unable to decode stdout'
            try:
                err_text = err_b.decode('utf-8', errors='replace') if isinstance(err_b, (bytes, bytearray)) else str(err_b)
            except Exception:
                err_text = 'Unable to decode stderr'
            if out_text:
                st.text(out_text)
            if err_text:
                st.text(err_text)


def load_metrics():
    if os.path.exists(RESULTS_CSV):
        try:
            df = pd.read_csv(RESULTS_CSV, index_col=0)
            return df
        except Exception:
            return None
    return None


def show_plots_grid():
    imgs = sorted([f for f in os.listdir(PLOTS_DIR) if f.lower().endswith('.png')])
    cols = st.columns(3)
    i = 0
    for img in imgs:
        img_path = os.path.join(PLOTS_DIR, img)
        with cols[i % 3]:
            try:
                # Open as binary and pass bytes to st.image to avoid path/encoding issues
                with open(img_path, 'rb') as fh:
                    st.image(fh.read(), caption=img, use_column_width=True)
            except Exception as e:
                st.write(f"Unable to load {img}: {e}")
        i += 1


# Main layout
st.markdown('# 🤖 House Price Dashboard')
left, right = st.columns([3,1])

with left:
    st.markdown('**Interactive controls & visualizations**')
    if run_button:
        run_training()

    if os.path.exists(MODEL_PATH):
        st.success('Model found: models/best_model.pkl')
        if st.button('Download Model (.pkl)'):
            with open(MODEL_PATH, 'rb') as f:
                st.download_button('Click to download', f, file_name='best_model.pkl')
    else:
        st.warning('No trained model found. Click `Train / Retrain Model` to train.')

    if show_metrics:
        st.markdown('**Model Metrics**')
        metrics = load_metrics()
        if metrics is not None:
            st.dataframe(metrics.style.format({
                'MAE':'{:.0f}','RMSE':'{:.0f}','R2':'{:.4f}'
            }))
        else:
            st.info('No metrics available yet. Run training to generate `outputs/results.csv`.')

    if show_plots:
        st.markdown('**Plots**')
        if os.path.exists(PLOTS_DIR):
            show_plots_grid()
        else:
            st.info('No plots found. Run training to generate plots.')

with right:
    st.markdown('**Quick Predict**')
    area = st.number_input('Area (sqft)', min_value=100, max_value=10000, value=1200)
    bedrooms = st.selectbox('Bedrooms', [1,2,3,4,5], index=2)
    bathrooms = st.selectbox('Bathrooms', [1,2,3,4,5], index=1)
    location = st.selectbox('Location', ['Koramangala','Indiranagar','Whitefield','HSR Layout','Marathahalli','JP Nagar','Bannerghatta','Yelahanka'])
    age = st.slider('Age (years)', 0, 50, 5)
    parking = st.selectbox('Parking', [0,1,2], index=1)
    furnishing = st.selectbox('Furnishing', ['Unfurnished','Semi','Furnished'], index=1)
    floor = st.number_input('Floor (0-based)', min_value=0, max_value=50, value=3)
    total_floors = st.number_input('Total Floors', min_value=1, max_value=100, value=8)

    if st.button('Estimate Price'):
        if os.path.exists(MODEL_PATH):
            # import prediction function from main.py predict_house_price
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location('main', os.path.join(PROJECT_ROOT, 'main.py'))
                main_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(main_mod)
                price = main_mod.predict_house_price(area, bedrooms, bathrooms, location, age, parking, furnishing, floor, total_floors)
                st.metric('Estimated Price (₹)', f"{price:,.0f}", delta=None)
            except Exception as e:
                st.error('Prediction failed: ' + str(e))
        else:
            st.warning('No model available — please train first.')

st.markdown('---')
st.markdown(f"**Last training run:** {st.session_state.get('last_run', 'Never')}  ")

st.markdown('### Notes')
st.markdown('- Theme: Metallic robo colors, accents and clean cards.')
st.markdown('- Click `Train / Retrain Model` to run the pipeline and regenerate plots & model.')
