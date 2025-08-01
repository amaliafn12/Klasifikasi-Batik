import streamlit as st
import cv2
import numpy as np
import pickle
from PIL import Image
import os

# Set page config for faster loading
st.set_page_config(
    page_title="Klasifikasi Batik",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load model and encoder with better error handling
@st.cache_resource(show_spinner=False)
def load_batik_model():
    """Load the trained model and label encoder with comprehensive error handling"""
    try:
        # Check if files exist
        if not os.path.exists('batik_model.keras'):
            st.error("❌ File model 'batik_model.keras' tidak ditemukan!")
            st.info("Pastikan file model ada di folder yang sama dengan aplikasi.")
            return None, None
            
        if not os.path.exists('label_encoder.pkl'):
            st.error("❌ File encoder 'label_encoder.pkl' tidak ditemukan!")
            st.info("Pastikan file encoder ada di folder yang sama dengan aplikasi.")
            return None, None
        
        # Import TensorFlow with proper error handling
        try:
            from tensorflow.keras.models import load_model
        except ImportError as e:
            st.error("❌ TensorFlow tidak terinstall!")
            st.info("Jalankan: pip install tensorflow")
            return None, None
        
        # Load model with error handling
        try:
            model = load_model('batik_model.keras', compile=False)
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            st.info("Pastikan file model tidak rusak dan kompatibel dengan versi TensorFlow.")
            return None, None
        
        # Load encoder with error handling
        try:
            with open('label_encoder.pkl', 'rb') as f:
                le = pickle.load(f)
        except Exception as e:
            st.error(f"❌ Error loading encoder: {str(e)}")
            st.info("Pastikan file encoder tidak rusak.")
            return None, None
        
        return model, le
        
    except Exception as e:
        st.error(f"❌ Error tidak terduga: {str(e)}")
        return None, None

def extract_features(image):
    """Extract features for the model - resize and flatten to match model input"""
    try:
        # Convert PIL to numpy array
        img_array = np.array(image)
        
        # Handle different image formats
        if len(img_array.shape) == 3:
            # RGB image - convert to grayscale
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        elif len(img_array.shape) == 2:
            # Already grayscale
            gray = img_array
        else:
            st.error("❌ Format gambar tidak didukung!")
            return None
        
        # Resize to 90x90 (8100 features when flattened)
        # This matches the model's expected input shape
        gray_resized = cv2.resize(gray, (90, 90))
        
        # Normalize pixel values to [0, 1]
        gray_normalized = gray_resized.astype(np.float32) / 255.0
        
        # Flatten to 1D array (8100 features)
        features = gray_normalized.flatten()
        
        # Verify feature shape
        if len(features) != 8100:
            st.error(f"❌ Jumlah fitur tidak sesuai: {len(features)} (harus 8100)")
            return None
        
        return features
            
    except Exception as e:
        st.error(f"❌ Error extracting features: {str(e)}")
        return None

# Main app
st.title('🎨 Klasifikasi Batik dengan Deep Learning')
st.write('Upload gambar batik untuk prediksi jenis batik.')

# Load model at startup with progress
with st.spinner('🔄 Loading model... This may take a few seconds...'):
    model, le = load_batik_model()

# Show model status
if model is None or le is None:
    st.error("❌ Model tidak dapat dimuat. Silakan periksa file model dan encoder.")
    st.info("Pastikan file berikut ada:")
    st.info("- batik_model.keras")
    st.info("- label_encoder.pkl")
    st.stop()

# File uploader
uploaded_file = st.file_uploader('Pilih gambar batik', type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    try:
        # Load and display image
        img = Image.open(uploaded_file)
        st.image(img, caption='Gambar batik yang diupload', use_container_width=True)
        
        # Preprocessing
        with st.spinner('🔄 Processing image...'):
            # Extract features directly from the original image
            feature = extract_features(img)
            
            if feature is None:
                st.error("❌ Gagal mengekstrak fitur dari gambar.")
                st.stop()
            
            # Reshape for model input
            feature = feature.reshape(1, -1)
            
            # Verify input shape
            if feature.shape[1] != 8100:
                st.error(f"❌ Shape input tidak sesuai: {feature.shape} (harus (1, 8100))")
                st.stop()
            
            # Prediction with error handling
            try:
                pred = model.predict(feature, verbose=0)
                class_idx = np.argmax(pred)
                class_name = le.classes_[class_idx]
                confidence = pred[0][class_idx]
            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
                st.info("Silakan coba upload gambar lain atau periksa format file.")
                st.stop()
        
        # Display results
        st.success(f"🎯 **Hasil prediksi:** {class_name}")
        st.info(f"📊 **Confidence:** {confidence:.2%}")
        
        # Show all class probabilities
        st.write("📈 **Probabilitas semua kelas:**")
        for i, (class_name, prob) in enumerate(zip(le.classes_, pred[0])):
            st.write(f"- {class_name}: {prob:.2%}")
                
    except Exception as e:
        st.error(f"❌ Error during processing: {str(e)}")
        st.error("Silakan coba upload gambar lain atau periksa format file.")
else:
    st.info('📁 Silakan upload gambar batik untuk diprediksi.') 