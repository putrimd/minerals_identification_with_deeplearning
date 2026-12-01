import streamlit as st
import pandas as pd
import numpy as np
import json
import tensorflow as tf
import requests
from pathlib import Path
from PIL import Image

# Google Drive model file ID
FILE_ID = '10b43irCrNFDbcOBdv67HaNTWZqiaeSYT'

# Model file path
MODEL_PATH = Path(__file__).parent / 'best_minerals_model.keras'

# Download model from Google Drive

def download_model():
    if not MODEL_PATH.exists():

        url = 'https://drive.google.com/uc'
        session = requests.Session()

        response = session.get(
            url,
            params={'export': 'download', 'id': FILE_ID},
            stream=True
        )

        print('Status Code:', response.status_code)
        print('Content-Type:', response.headers.get('Content-Type'))
        print('Response URL:', response.url)

        # Handle Google Drive download confirmation
        confirm_token = next(
            (value for key, value in response.cookies.items()
             if key.startswith('download_warning')),
            None
        )

        if confirm_token:
            response.close()
            response = session.get(
                url,
                params={
                    'export': 'download',
                    'id': FILE_ID,
                    'confirm': confirm_token
                },
                stream=True
            )

            print('Confirmation Content-Type:',
                  response.headers.get('Content-Type'))

        response.raise_for_status()

        content_type = response.headers.get('Content-Type', '')

        if 'text/html' in content_type:
            preview = response.raw.read(1000).decode(
                'utf-8', errors='replace'
            )
            print('Response Preview:', preview)

            raise RuntimeError(
                'Google Drive returned HTML instead of the model file. '
                'Check Streamlit Cloud logs.'
            )

        with open(MODEL_PATH, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

        response.close()

    return str(MODEL_PATH)



# Load model
@st.cache_resource
def load_model():
    model_path = download_model()
    return tf.keras.models.load_model(model_path)


best_model = load_model()

# Load class names
with open('class_names.json') as f:
    class_names = json.load(f)

IMG_SIZE = (224, 224)

st.info('This app is built with a machine learning model!')

# function to predict


def predict_images(files, model, class_names, preprocess_fn, top_k=3):
    images = []
    image_arrays = []

    for file in files:
        # Load image
        image_inf = Image.open(file).convert('RGB')
        image_resize = image_inf.resize(IMG_SIZE)

        x = np.array(image_resize)

        images.append(image_inf)
        image_arrays.append(x)

    # Convert to array
    x = np.array(image_arrays)

    # Preprocessing
    x = preprocess_fn(x)

    # Predict
    y_pred_proba = model.predict(x)

    results = []

    for i, proba in enumerate(y_pred_proba):
        top_idx = np.argsort(proba)[::-1][:top_k]

        predictions = [
            (class_names[j], float(proba[j]))
            for j in top_idx
        ]

        results.append((images[i], predictions))

    return results


def run():
    st.title('Minerals Identification')
    st.subheader('Please upload minerals image:')

    # upload images
    uploaded_files = st.file_uploader(
        'Upload mineral images',
        type=['jpg', 'jpeg', 'gif', 'png'],
        accept_multiple_files=True
    )
    if uploaded_files:
        st.subheader('Uploaded Images')
        cols = st.columns(min(len(uploaded_files), 3))

        for i, file in enumerate(uploaded_files):
            with cols[i % len(cols)]:
                st.image(file, caption=file.name, use_container_width=True)

        # predict button
        if st.button('Predict'):
            st.write('Predicting mineral classes...')
            # call function predict_images
            results = predict_images(
                files=uploaded_files,
                model=best_model,
                class_names=class_names,
                preprocess_fn=tf.keras.applications.vgg16.preprocess_input,
                top_k=3
            )
            st.subheader('Prediction Result')
            for i, (image, predictions) in enumerate(results):
                st.markdown(f'## Image {i+1}')
                col1, col2 = st.columns([1,2])

                with col1:
                    st.image(image, use_column_width=True)

                with col2:
                    predicted_class, confidence=predictions[0]
                    st.success(f'Predicted mineral: {predicted_class}')
                    for mineral, score in predictions:
                        st.write(f'{mineral}: {score:.4f}')
                        st.progress(score)

   
if __name__=='__main__':
    run()
