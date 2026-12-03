"""Streamlit interface for the BLIP image captioning application."""

from __future__ import annotations

import hashlib

import streamlit as st

from caption_generator import CaptionGenerator
from image_processor import ImageValidationError, open_uploaded_image

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="🖼️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #f5f8ff 0%, #ffffff 48%); }
    .block-container { max-width: 900px; padding-top: 2.5rem; padding-bottom: 3rem; }
    .hero { text-align: center; padding: 1.3rem 0 1.6rem; }
    .hero h1 { color: #172554; font-size: 2.55rem; margin-bottom: .35rem; }
    .hero p { color: #52627a; font-size: 1.08rem; }
    [data-testid="stImage"] { display: flex; justify-content: center; }
    </style>
    <div class="hero">
      <h1>AI Image Caption Generator</h1>
      <p>Upload a picture and let a pretrained AI model describe what it sees.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the pretrained BLIP model...")
def get_caption_generator() -> CaptionGenerator:
    """Keep the large model in memory between Streamlit reruns."""
    return CaptionGenerator.load()


st.write(
    "Choose a JPG, JPEG, or PNG image (up to 10 MB). "
    "Your image is processed locally by the app after the model is downloaded."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG, and PNG. Maximum size: 10 MB.",
)

if uploaded_file is None:
    st.info("Upload an image to get started.")
    st.stop()

image_bytes = uploaded_file.getvalue()
image_id = hashlib.sha256(image_bytes).hexdigest()

if len(image_bytes) > MAX_UPLOAD_BYTES:
    st.error("This image is larger than 10 MB. Please choose a smaller file.")
    st.stop()

try:
    image = open_uploaded_image(image_bytes, uploaded_file.name)
except ImageValidationError as exc:
    st.error(str(exc))
    st.stop()

if st.session_state.get("image_id") != image_id:
    st.session_state["image_id"] = image_id
    st.session_state.pop("caption", None)

st.image(image, caption=uploaded_file.name, use_container_width=True)

generate_column, regenerate_column = st.columns(2)
generate_clicked = generate_column.button(
    "Generate Caption",
    type="primary",
    use_container_width=True,
)
regenerate_clicked = regenerate_column.button(
    "Regenerate Caption",
    use_container_width=True,
    help="Ask the model for another varied description of this image.",
)

if generate_clicked or regenerate_clicked:
    try:
        with st.spinner("Analyzing the image and generating a caption..."):
            caption_generator = get_caption_generator()
            caption = caption_generator.generate_caption(
                image,
                sample=regenerate_clicked,
            )
        st.session_state["caption"] = caption
    except Exception as exc:
        st.error(
            "Caption generation failed. Check your internet connection the first "
            "time you run the app, available memory, and the error details below."
        )
        st.exception(exc)

caption = st.session_state.get("caption")
if caption:
    st.subheader("Generated caption")
    with st.container(border=True):
        st.write(caption)
    st.download_button(
        "Download caption",
        data=caption + "\n",
        file_name="image_caption.txt",
        mime="text/plain",
        use_container_width=True,
    )
    if st.button("Clear caption", use_container_width=True):
        st.session_state.pop("caption", None)
        st.rerun()

with st.expander("About the model"):
    st.write(
        "This app uses Salesforce BLIP base, a pretrained image-to-text model. "
        "Its vision transformer encodes image patches, and its text decoder "
        "generates a caption from those visual features. The model is downloaded "
        "from Hugging Face the first time a caption is requested and then cached."
    )
