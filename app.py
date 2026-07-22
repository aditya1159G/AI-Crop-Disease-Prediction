"""
app.py
=====================================================================
Streamlit front-end for the AI Crop Disease Prediction System.

Provides a modern, responsive, green-themed web UI where a user can:
    1. Upload a leaf image
    2. Preview the uploaded image
    3. Trigger prediction via a button
    4. View the predicted disease name, confidence score, a
       Healthy/Diseased status badge, a description of the condition,
       and a suggested treatment.

This app does NOT retrain or redefine the model — it reuses the
existing prediction pipeline in predict.py (which itself loads
models/best_model.keras), keeping inference logic in one place.

Run with:
    streamlit run app.py
=====================================================================
"""

import sys
import logging
from pathlib import Path

import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------
# Import predict_image from the existing src/predict.py module.
# The src/ directory is added to sys.path so this app can be run from
# the project root without modifying predict.py.
# ---------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from predict import predict_image
except ImportError as e:
    st.error(
        "Could not import 'predict_image' from src/predict.py. "
        "Ensure the project structure is intact and dependencies are installed."
    )
    st.stop()


# =====================================================================
# LOGGING CONFIGURATION
# =====================================================================
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("app")
logger.setLevel(logging.INFO)

if not logger.handlers:
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_DIR / "app.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


# =====================================================================
# STATIC KNOWLEDGE BASE: DISEASE DESCRIPTIONS & TREATMENT SUGGESTIONS
# =====================================================================
# Keyed by the exact PlantVillage class folder names so lookups map
# 1:1 with predict_image()'s returned disease_name. Covers all 38
# standard PlantVillage classes. A generic fallback is used for any
# class not found here (e.g. if the dataset/classes change later).
# =====================================================================
DISEASE_INFO = {
    "Apple___Apple_scab": {
        "description": "A fungal disease causing dark, scabby lesions on leaves and fruit, reducing fruit quality and yield.",
        "treatment": "Apply fungicides (e.g. captan or myclobutanil) starting at bud break; prune to improve air circulation; remove fallen leaves.",
    },
    "Apple___Black_rot": {
        "description": "A fungal infection causing leaf spots, fruit rot, and cankers on branches.",
        "treatment": "Prune out cankers and dead wood; apply fungicide sprays during the growing season; remove mummified fruit.",
    },
    "Apple___Cedar_apple_rust": {
        "description": "A fungal disease producing bright orange-yellow spots on leaves, requiring a nearby cedar host to complete its life cycle.",
        "treatment": "Apply protectant fungicides in spring; remove nearby cedar/juniper hosts if possible; choose resistant apple varieties.",
    },
    "Apple___healthy": {
        "description": "No disease detected. The leaf shows healthy, uniform coloration with no visible lesions or discoloration.",
        "treatment": "No treatment needed. Maintain regular watering, balanced fertilization, and routine monitoring.",
    },
    "Blueberry___healthy": {
        "description": "No disease detected. The plant shows normal healthy foliage.",
        "treatment": "No treatment needed. Continue standard care: proper soil pH, mulching, and regular monitoring.",
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "description": "A fungal disease causing white, powdery patches on leaves and shoots, which can stunt growth.",
        "treatment": "Apply sulfur-based or systemic fungicides; improve air circulation through pruning; avoid excess nitrogen fertilization.",
    },
    "Cherry_(including_sour)___healthy": {
        "description": "No disease detected. The leaf appears healthy with no signs of powdery mildew or other infection.",
        "treatment": "No treatment needed. Maintain routine orchard care and monitoring.",
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "description": "A fungal disease producing rectangular gray-to-tan lesions on leaves, which can reduce photosynthesis and yield.",
        "treatment": "Rotate crops; use resistant hybrids; apply foliar fungicides if disease pressure is high.",
    },
    "Corn_(maize)___Common_rust_": {
        "description": "A fungal disease causing small, reddish-brown pustules scattered across both leaf surfaces.",
        "treatment": "Plant rust-resistant hybrids; apply fungicide if infection is severe and detected early in the season.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "description": "A fungal disease causing long, elliptical grayish-green lesions on leaves, potentially reducing yield significantly.",
        "treatment": "Use resistant hybrids; rotate with non-host crops; apply fungicides at early disease onset.",
    },
    "Corn_(maize)___healthy": {
        "description": "No disease detected. The leaf shows healthy green coloration with no visible lesions.",
        "treatment": "No treatment needed. Continue standard irrigation and fertilization practices.",
    },
    "Grape___Black_rot": {
        "description": "A fungal disease causing circular brown leaf spots and shriveled, mummified fruit.",
        "treatment": "Remove mummified berries and infected debris; apply fungicides from early spring through fruit development.",
    },
    "Grape___Esca_(Black_Measles)": {
        "description": "A complex fungal trunk disease causing striped/tiger-stripe leaf discoloration and berry spotting.",
        "treatment": "Prune out and destroy infected wood; avoid pruning during wet conditions; there is no complete cure, so focus on prevention.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "description": "A fungal disease causing irregular dark brown spots on grape leaves, which can lead to premature defoliation.",
        "treatment": "Apply copper-based or systemic fungicides; remove infected leaves; improve canopy air circulation.",
    },
    "Grape___healthy": {
        "description": "No disease detected. The leaf shows healthy coloration with no visible lesions.",
        "treatment": "No treatment needed. Maintain regular vineyard care and monitoring.",
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "description": "A severe bacterial disease spread by psyllid insects, causing yellow shoots, blotchy mottled leaves, and misshapen, bitter fruit. Currently incurable.",
        "treatment": "Remove and destroy infected trees to prevent spread; control psyllid populations with insecticides; plant certified disease-free stock.",
    },
    "Peach___Bacterial_spot": {
        "description": "A bacterial disease causing small dark lesions on leaves and fruit, sometimes leading to leaf drop.",
        "treatment": "Apply copper-based bactericides; plant resistant varieties; avoid overhead irrigation that spreads bacteria.",
    },
    "Peach___healthy": {
        "description": "No disease detected. The leaf shows healthy, normal coloration.",
        "treatment": "No treatment needed. Continue standard orchard maintenance.",
    },
    "Pepper__bell___Bacterial_spot": {
        "description": "A bacterial disease causing water-soaked spots on leaves and fruit that later turn brown and scabby.",
        "treatment": "Apply copper-based bactericides; use disease-free seed; avoid working in fields when foliage is wet.",
    },
    "Pepper__bell___healthy": {
        "description": "No disease detected. The leaf shows healthy green coloration with no visible spotting.",
        "treatment": "No treatment needed. Maintain regular watering and fertilization schedule.",
    },
    "Potato___Early_blight": {
        "description": "A fungal disease causing dark concentric-ring lesions ('target spots') on older leaves first.",
        "treatment": "Apply fungicides (e.g. chlorothalonil or mancozeb); rotate crops; remove infected plant debris.",
    },
    "Potato___Late_blight": {
        "description": "An aggressive fungal-like (oomycete) disease causing rapidly spreading dark, water-soaked lesions; historically responsible for major crop losses.",
        "treatment": "Apply systemic fungicides promptly; destroy infected plants; avoid overhead irrigation; plant certified disease-free seed potatoes.",
    },
    "Potato___healthy": {
        "description": "No disease detected. The leaf shows healthy coloration with no visible lesions.",
        "treatment": "No treatment needed. Continue standard crop management practices.",
    },
    "Raspberry___healthy": {
        "description": "No disease detected. The plant shows normal healthy foliage.",
        "treatment": "No treatment needed. Maintain routine pruning and monitoring.",
    },
    "Soybean___healthy": {
        "description": "No disease detected. The leaf shows healthy green coloration with no visible symptoms.",
        "treatment": "No treatment needed. Continue standard crop management practices.",
    },
    "Squash___Powdery_mildew": {
        "description": "A fungal disease producing white powdery patches on leaves and stems, reducing photosynthesis and yield.",
        "treatment": "Apply sulfur or potassium bicarbonate-based fungicides; improve air circulation; avoid overhead watering.",
    },
    "Strawberry___Leaf_scorch": {
        "description": "A fungal disease causing small purple spots that merge into larger scorched-looking blotches on leaves.",
        "treatment": "Remove infected leaves after harvest; apply fungicides; ensure good air circulation between plants.",
    },
    "Strawberry___healthy": {
        "description": "No disease detected. The leaf shows healthy, uniform green coloration.",
        "treatment": "No treatment needed. Maintain regular watering and mulching practices.",
    },
    "Tomato_Bacterial_spot": {
        "description": "A bacterial disease causing small, dark, water-soaked spots on leaves, stems, and fruit.",
        "treatment": "Apply copper-based bactericides; use disease-free seed/transplants; avoid overhead irrigation.",
    },
    "Tomato_Early_blight": {
        "description": "A fungal disease producing dark concentric-ring ('target spot') lesions, usually starting on lower/older leaves.",
        "treatment": "Apply fungicides (chlorothalonil, mancozeb); remove lower infected leaves; mulch to reduce soil splash.",
    },
    "Tomato_Late_blight": {
        "description": "An aggressive oomycete disease causing rapidly spreading dark, greasy-looking lesions on leaves and fruit.",
        "treatment": "Apply systemic fungicides immediately; remove and destroy infected plants; avoid overhead watering; ensure good spacing for airflow.",
    },
    "Tomato_Leaf_Mold": {
        "description": "A fungal disease causing pale green-to-yellow spots on upper leaf surfaces with olive-green mold underneath, favored by high humidity.",
        "treatment": "Improve ventilation and reduce humidity (especially in greenhouses); apply fungicides; avoid overhead watering.",
    },
    "Tomato_Septoria_leaf_spot": {
        "description": "A fungal disease causing small, circular spots with dark borders and light gray centers, mainly on lower leaves.",
        "treatment": "Remove infected lower leaves; apply fungicides; avoid overhead irrigation; rotate crops annually.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "description": "A pest infestation (not a disease) causing stippled, yellowing leaves and fine webbing, especially under hot, dry conditions.",
        "treatment": "Apply miticides or insecticidal soap; increase humidity; introduce natural predators such as predatory mites.",
    },
    "Tomato__Target_Spot": {
        "description": "A fungal disease causing brown lesions with concentric rings, resembling a target, on leaves and fruit.",
        "treatment": "Apply fungicides; remove infected debris; improve air circulation through proper plant spacing.",
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": "A viral disease transmitted by whiteflies, causing upward leaf curling, yellowing, and stunted plant growth.",
        "treatment": "Control whitefly populations with insecticides/sticky traps; remove infected plants; use virus-resistant tomato varieties.",
    },
    "Tomato__Tomato_mosaic_virus": {
        "description": "A viral disease causing mottled light/dark green patterns on leaves, leaf distortion, and stunted growth.",
        "treatment": "Remove and destroy infected plants; disinfect tools between uses; use resistant varieties and virus-free seed.",
    },
    "Tomato_healthy": {
        "description": "No disease detected. The leaf shows healthy, uniform green coloration with no visible lesions.",
        "treatment": "No treatment needed. Maintain regular watering, fertilization, and monitoring.",
    },
}

GENERIC_FALLBACK_INFO = {
    "description": "Detailed information for this specific class is not yet available in the knowledge base.",
    "treatment": "Please consult a local agricultural extension office or plant pathologist for a tailored treatment plan.",
}

def get_disease_info(disease_name: str) -> dict:
    """
    Looks up the description and suggested treatment for a predicted
    disease class, falling back to a generic message if the class is
    not present in the local knowledge base.

    Args:
        disease_name (str): The predicted class name, e.g. "Tomato_Late_blight".

    Returns:
        dict: A dict with 'description' and 'treatment' keys.
    """
    return DISEASE_INFO.get(disease_name, GENERIC_FALLBACK_INFO)


def format_display_name(disease_name: str) -> str:
    """
    Converts a raw PlantVillage class name (e.g. "Tomato_Late_blight")
    into a human-friendly display string (e.g. "Tomato - Late Blight").

    Args:
        disease_name (str): Raw class name from the model.

    Returns:
        str: Human-readable formatted name.
    """
    try:
        crop, condition = disease_name.split("___", 1)
        crop = crop.replace("_", " ").strip()
        condition = condition.replace("_", " ").strip()
        return f"{crop} — {condition}"
    except ValueError:
        # Fallback if the class name doesn't follow the expected pattern
        return disease_name.replace("_", " ")


def is_healthy(disease_name: str) -> bool:
    """
    Determines whether a predicted class represents a healthy plant,
    based on the "healthy" keyword convention used in PlantVillage
    class names.

    Args:
        disease_name (str): The predicted class name.

    Returns:
        bool: True if the class represents a healthy plant, else False.
    """
    return "healthy" in disease_name.lower()


# =====================================================================
# STREAMLIT PAGE CONFIGURATION
# =====================================================================
st.set_page_config(
    page_title="AI Crop Disease Prediction",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =====================================================================
# CUSTOM CSS — MODERN, RESPONSIVE, GREEN-THEMED UI
# =====================================================================
st.markdown(
    """
    <style>
        /* ---- Global background & font ---- */
        .stApp {
            background: linear-gradient(180deg, #f4faf5 0%, #eaf6ec 100%);
            font-family: 'Segoe UI', 'Helvetica Neue', sans-serif;
        }

        /* ---- Header banner ---- */
        .app-header {
            background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 50%, #43a047 100%);
            padding: 2.2rem 1.5rem;
            border-radius: 18px;
            text-align: center;
            box-shadow: 0 8px 24px rgba(27, 94, 32, 0.25);
            margin-bottom: 2rem;
        }
        .app-header h1 {
            color: #ffffff;
            font-size: clamp(1.8rem, 4vw, 2.6rem);
            font-weight: 800;
            margin: 0;
            letter-spacing: 0.5px;
        }
        .app-header p {
            color: #e8f5e9;
            font-size: clamp(0.9rem, 2vw, 1.05rem);
            margin-top: 0.5rem;
        }

        /* ---- Card containers ---- */
        .info-card {
            background: #ffffff;
            border-radius: 16px;
            padding: 1.5rem 1.6rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
            border: 1px solid #e0f0e2;
            margin-bottom: 1.2rem;
        }
        .info-card h4 {
            color: #1b5e20;
            margin-top: 0;
            margin-bottom: 0.6rem;
            font-size: 1.05rem;
            font-weight: 700;
        }
        .info-card p {
            color: #333333;
            font-size: 0.95rem;
            line-height: 1.5;
            margin: 0;
        }

        /* ---- Status badges ---- */
        .badge {
            display: inline-block;
            padding: 0.35rem 1rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
            letter-spacing: 0.3px;
            margin-bottom: 0.8rem;
        }
        .badge-healthy {
            background-color: #d7f5db;
            color: #1b5e20;
            border: 1.5px solid #2e7d32;
        }
        .badge-diseased {
            background-color: #fde3e3;
            color: #b71c1c;
            border: 1.5px solid #c62828;
        }

        /* ---- Disease name & confidence ---- */
        .disease-name {
            font-size: clamp(1.3rem, 3vw, 1.7rem);
            font-weight: 800;
            color: #1B5E20;
            margin-bottom: 0.3rem;
        }
        .confidence-text {
            font-size: 1rem;
            color: #444444;
            margin-bottom: 1rem;
        }

        /* ---- Predict button ---- */
        div.stButton > button {
            background: linear-gradient(135deg, #2e7d32, #43a047);
            color: white;
            font-weight: 700;
            font-size: 1rem;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.4rem;
            width: 100%;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(46, 125, 50, 0.35);
            color: white;
        }

        /* ---- Progress bar (confidence) color override ---- */
        div[data-testid="stProgress"] div[role="progressbar"] > div {
            background-color: #2e7d32;
        }

        /* ---- Footer ---- */
        .app-footer {
            text-align: center;
            color: #6b8f6e;
            font-size: 0.8rem;
            margin-top: 2.5rem;
            padding-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# HEADER
# =====================================================================
st.markdown(
    """
    <div class="app-header">
        <h1>🌿 AI Crop Disease Prediction</h1>
        <p>Upload a leaf image to instantly detect crop diseases and get treatment recommendations</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# MAIN LAYOUT — TWO COLUMNS (UPLOAD | RESULTS)
# =====================================================================
col_upload, col_results = st.columns([1, 1.2], gap="large")

with col_upload:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("#### 📤 Upload Leaf Image")

    uploaded_file = st.file_uploader(
        label="Choose an image file",
        type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image")
        except Exception as e:
            logger.exception(f"Failed to open uploaded image: {e}")
            st.error("⚠️ Could not open the uploaded file. Please upload a valid image.")
            image = None
    else:
        image = None
        st.info("👆 Please upload a leaf image (JPG, JPEG, PNG, or BMP) to get started.")

    predict_clicked = st.button("🔍 Predict Disease", disabled=(image is None))
    st.markdown("</div>", unsafe_allow_html=True)


with col_results:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown(  "<h3 style='color:#8B0000;'>📋 Prediction Results</h3>",
    unsafe_allow_html=True,)

    if predict_clicked and uploaded_file is not None:
        with st.spinner("Analyzing image, please wait..."):
            try:
        # Save uploaded image
                temp_dir = Path("outputs/temp_uploads")
                temp_dir.mkdir(parents=True, exist_ok=True)
                temp_image_path = temp_dir / uploaded_file.name

                image.save(temp_image_path, format="JPEG")
                st.write(f"Saved image to: {temp_image_path}")

        # Predict
                disease_name, confidence = predict_image(str(temp_image_path))

                healthy = is_healthy(disease_name)
                display_name = format_display_name(disease_name)
                disease_info = get_disease_info(disease_name)

        # ---- Status badge ----
                if healthy:
                  st.markdown(
                '<span class="badge badge-healthy">✅ HEALTHY</span>',
                unsafe_allow_html=True,
            )
                else:
                 st.markdown(
                '<span class="badge badge-diseased">⚠️ DISEASED</span>',
                unsafe_allow_html=True,
            )

        # ---- Disease name & confidence ----
                 st.markdown(
            f'<div class="disease-name">{display_name}</div>',
            unsafe_allow_html=True,
        )

                 st.markdown(
            f'<div class="confidence-text">Confidence Score: <strong>{confidence:.2f}%</strong></div>',
            unsafe_allow_html=True,
        )

                st.progress(min(confidence, 100) / 100)

                st.markdown("<br>", unsafe_allow_html=True)

        # ---- Description ----
                st.markdown( "<h4 style='color:green;'>🩺 Disease Description</h4>",
    unsafe_allow_html=True,)
                st.markdown(
    f"<p style='color:#000000; font-size:17px;'>{disease_info['description']}</p>",
    unsafe_allow_html=True,
)

                st.markdown("<br>", unsafe_allow_html=True)

        # ---- Treatment ----
                st.markdown( "<h4 style='color:blue;'>💊 Suggested Treatment</h4>",
    unsafe_allow_html=True,)
                st.markdown(
    f"<p style='color:#000000; font-size:17px;'>{disease_info['treatment']}</p>",
    unsafe_allow_html=True,
)

                logger.info(
            f"Prediction displayed: {disease_name} | Confidence: {confidence:.2f}% | Healthy: {healthy}"
        )

            except Exception as e:
                logger.exception(f"Prediction failed in Streamlit app: {e}")
                st.error(f"⚠️ Prediction failed:\n{e}")


# =====================================================================
# FOOTER
# =====================================================================
st.markdown(
    """
    <div class="app-footer">
        AI Crop Disease Prediction System · Powered by MobileNetV2 &amp; TensorFlow
    </div>
    """,
    unsafe_allow_html=True,
)
