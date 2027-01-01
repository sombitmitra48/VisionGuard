
import streamlit as st
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from src.inference import load_model, predict_image


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VisionGuard | AI Inspection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    .main-heading {
        font-size: 42px;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 0;
    }

    .sub-heading {
        color: #9CA3AF;
        font-size: 16px;
        margin-top: 5px;
        margin-bottom: 25px;
    }

    .result-normal {
        background: rgba(22, 163, 74, 0.15);
        border: 1px solid #16A34A;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: #22C55E;
        font-size: 27px;
        font-weight: 800;
    }

    .result-defective {
        background: rgba(220, 38, 38, 0.15);
        border: 1px solid #DC2626;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: #EF4444;
        font-size: 27px;
        font-weight: 800;
    }

    .section-heading {
        font-size: 21px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .footer {
        text-align: center;
        color: #9CA3AF;
        font-size: 13px;
        padding-top: 20px;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def get_model():
    return load_model()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🔍 VisionGuard")

    st.caption("AI Manufacturing Inspection")

    st.divider()

    st.subheader("System Information")

    st.write("**Architecture:** ResNet-18")
    st.write("**Framework:** PyTorch")
    st.write("**Task:** Binary Classification")
    st.write("**Classes:** Normal / Defective")

    st.divider()

    st.subheader("How to use")

    st.write("1. Upload a product image.")
    st.write("2. Preview the uploaded image.")
    st.write("3. Click Analyze Image.")
    st.write("4. View the AI prediction.")

    st.divider()

    st.caption("VisionGuard | Educational ML Project")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-heading">VisionGuard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-heading">'
    'AI-Powered Manufacturing Defect Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# INTRODUCTION
# ==========================================

st.markdown(
    """
    Upload a product image and let the trained AI model
    classify it as **Normal** or **Defective**.
    """
)

st.info("Supported formats: JPG, JPEG and PNG")


# ==========================================
# IMAGE UPLOAD AND PREVIEW
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Product Image",
    type=["jpg", "jpeg", "png"],
    key="product_image"
)


if uploaded_file is not None:

    try:

        # Read the complete uploaded file independently.
        image_bytes = uploaded_file.getvalue()

        # Decode image from memory.
        with Image.open(BytesIO(image_bytes)) as uploaded_image:

            uploaded_image.load()

            # Create an independent RGB image.
            image = uploaded_image.convert("RGB").copy()

        st.divider()

        image_column, result_column = st.columns(
            [1, 1],
            gap="large"
        )

        # ----------------------------------
        # IMAGE PREVIEW
        # ----------------------------------

        with image_column:

            st.markdown(
                '<div class="section-heading">Product Image</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True,
                output_format="PNG"
            )

            st.caption(
                f"Image dimensions: {image.width} × {image.height} pixels"
            )

        # ----------------------------------
        # INSPECTION ANALYSIS
        # ----------------------------------

        with result_column:

            st.markdown(
                '<div class="section-heading">Inspection Analysis</div>',
                unsafe_allow_html=True
            )

            st.write(
                "Click below to run the trained ResNet-18 model."
            )

            analyze_button = st.button(
                "🔍 Analyze Image",
                type="primary",
                use_container_width=True
            )

            if analyze_button:

                try:

                    with st.spinner(
                        "Analyzing product image..."
                    ):

                        model, device = get_model()

                        result = predict_image(
                            image,
                            model,
                            device
                        )

                    st.divider()

                    predicted_class = result["predicted_class"]

                    if predicted_class == "Normal":

                        st.markdown(
                            """
                            <div class="result-normal">
                                ✓ NORMAL PRODUCT
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    else:

                        st.markdown(
                            """
                            <div class="result-defective">
                                ⚠ DEFECTIVE PRODUCT
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    st.markdown("### Prediction Probabilities")

                    normal_probability = result["normal_probability"]

                    defective_probability = result["defective_probability"]

                    st.write(
                        f"**Normal:** {normal_probability * 100:.2f}%"
                    )

                    st.progress(normal_probability)

                    st.write(
                        f"**Defective:** "
                        f"{defective_probability * 100:.2f}%"
                    )

                    st.progress(defective_probability)

                    st.caption(
                        "These scores represent the model's "
                        "classification probabilities."
                    )

                    st.success(
                        "Image analysis completed successfully."
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

            else:

                st.info(
                    "Click Analyze Image to view the prediction."
                )

    except (UnidentifiedImageError, OSError, ValueError) as error:

        st.error(
            f"Unable to display this image. Please upload a valid "
            f"JPG, JPEG or PNG file. Details: {error}"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div class="footer">
        VisionGuard | ResNet-18 Transfer Learning | PyTorch
        <br><br>
        For educational demonstration purposes only.
        Not validated for real-world industrial quality-control decisions.
    </div>
    """,
    unsafe_allow_html=True
)