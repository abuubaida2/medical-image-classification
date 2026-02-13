import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


@st.cache_resource(show_spinner=False)
def load_model():
    try:
        model = tf.keras.models.load_model("pneumonia_model.h5")
        st.sidebar.success("Model loaded successfully!")
        return model
    except Exception as e:
        st.sidebar.error("No trained model found. Using dummy predictions.")
        return None

model = load_model()


st.set_page_config(page_title="Pneumonia Detector", layout="wide")


st.title("Medical Image Classification - Pneumonia Detector")
st.markdown("**By Abu Ubaida**")  

st.markdown("Upload a chest X-ray image and the model will predict if it shows **Pneumonia** or **Normal** lungs.")


st.sidebar.title("Info & Instructions")
st.sidebar.markdown("""
- CNN model trained on 5000+ X-ray images  
- Accuracy: ~95% (after improvements)  
- Upload image: JPG, PNG, JPEG  
- Prediction shows **Confidence %**  
- Dataset: Chest X-Ray Images (Pneumonia)
""")

# Show training metrics if file exists
metrics_file = "training_history.npz"
if os.path.exists(metrics_file):
    history = np.load(metrics_file)
    st.sidebar.subheader("Training Metrics")
    fig, ax = plt.subplots(1, 2, figsize=(8,3))
    
    # Accuracy plot
    ax[0].plot(history['accuracy'], label='Train Accuracy')
    ax[0].plot(history['val_accuracy'], label='Val Accuracy')
    ax[0].set_title("Accuracy")
    ax[0].legend()
    
    # Loss plot
    ax[1].plot(history['loss'], label='Train Loss')
    ax[1].plot(history['val_loss'], label='Val Loss')
    ax[1].set_title("Loss")
    ax[1].legend()
    
    st.sidebar.pyplot(fig)

# -------------------------------
# Display Confusion Matrix if exists
# -------------------------------
cm_file = "confusion_matrix.png"
if os.path.exists(cm_file):
    st.sidebar.subheader("Confusion Matrix (Test Set)")
    cm_image = Image.open(cm_file)
    st.sidebar.image(cm_image, use_column_width=True)

# -------------------------------
# Two-column Layout
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader(
        "Upload a Chest X-Ray Image",
        type=["jpg", "jpeg", "png"],
        help="Drag & drop your image or click to select. Max 200MB"
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

with col2:
    if uploaded_file:
        # Preprocess image
        img_array = np.array(image.resize((150,150)))/255.0
        img_array = np.expand_dims(img_array, axis=0)

        if model:
            prediction = model.predict(img_array)
            prob = float(prediction[0][0])

            st.subheader("Prediction Result")
            st.write(f"Model Confidence: {prob*100:.2f}%")

            if prob > 0.65:
                st.error("Prediction: Pneumonia")
            else:
                st.success("Prediction: Normal")
        else:
            st.warning("No trained model loaded. Dummy prediction: Normal")
            st.write("Confidence: 50%")

# -------------------------------
# Footer with your name
# -------------------------------
st.markdown("---")
st.markdown("Developed by Abu Ubaida using Python, TensorFlow & Streamlit")
