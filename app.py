import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Segmentasi Citra Medis",
    page_icon="🩻",
    layout="wide"
)

st.title("Aplikasi Segmentasi Citra Medis")
st.write("Grayscale, Thresholding, dan Operasi Morfologi")

# Informasi mahasiswa
with st.sidebar:
    st.title("About Me")
    st.write("Nama: Nicky Marwantris")
    st.write("Program Studi: Teknik Biomedis")
    st.write("Universitas PGRI Yogyakarta")
    st.write("Mata Kuliah: Modalitas Citra Medis")

# 1. Upload gambar
st.header("1. Upload Gambar X-Ray")

uploaded = st.file_uploader(
    "Pilih gambar /content/XRAY TB PARU.png",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:

    file_bytes = np.asarray(
        bytearray(uploaded.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        st.error("Gambar gagal dibaca.")
        st.stop()

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 2. Original image
    st.header("2. Original Medical Image")
    st.image(
        img_rgb,
        caption="Gambar X-Ray Asli",
        use_container_width=True
    )

    # 3. Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    st.header("3. Grayscale Image")
    st.image(
        gray,
        caption="Hasil Grayscale",
        use_container_width=True
    )

    # Histogram
    st.subheader("Histogram Grayscale")

    fig, ax = plt.subplots()
    ax.hist(gray.ravel(), bins=256, range=(0, 256))
    ax.set_title("Grayscale Histogram")
    ax.set_xlabel("Intensitas Piksel")
    ax.set_ylabel("Jumlah Piksel")

    st.pyplot(fig)
    plt.close(fig)

    # 4. Otsu Thresholding
    st.header("4. Otsu Thresholding")

    otsu_value, otsu_result = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    st.write(f"Nilai Threshold Otsu: {otsu_value:.0f}")

    col1, col2 = st.columns(2)

    with col1:
        st.image(gray, caption="Grayscale")

    with col2:
        st.image(otsu_result, caption="Hasil Otsu")

    # 5. Manual Thresholding
    st.header("5. Manual Thresholding")

    threshold = st.slider(
        "Atur nilai Threshold",
        min_value=0,
        max_value=255,
        step=5,
        value=127
    )

    _, manual_result = cv2.threshold(
        gray, threshold, 255, cv2.THRESH_BINARY
    )

    col1, col2 = st.columns(2)

    with col1:
        st.image(gray, caption="Grayscale")

    with col2:
        st.image(manual_result, caption="Hasil Manual Threshold")

    # 6. Operasi Morfologi
    st.header("6. Operasi Morfologi")

    operation = st.selectbox(
        "Pilih Operasi",
        ["Erosi", "Dilasi", "Opening", "Closing"]
    )

    kernel_size = st.slider(
        "Kernel Size",
        min_value=1,
        max_value=15,
        step=2,
        value=3
    )

    iterations = st.slider(
        "Iterations",
        min_value=1,
        max_value=5,
        value=1
    )

    kernel = np.ones(
        (kernel_size, kernel_size),
        np.uint8
    )

    if operation == "Erosi":
        result = cv2.erode(
            otsu_result, kernel, iterations=iterations
        )

    elif operation == "Dilasi":
        result = cv2.dilate(
            otsu_result, kernel, iterations=iterations
        )

    elif operation == "Opening":
        result = cv2.morphologyEx(
            otsu_result, cv2.MORPH_OPEN,
            kernel, iterations=iterations
        )

    else:
        result = cv2.morphologyEx(
            otsu_result, cv2.MORPH_CLOSE,
            kernel, iterations=iterations
        )

    col1, col2 = st.columns(2)

    with col1:
        st.image(otsu_result, caption="Sebelum Morfologi")

    with col2:
        st.image(result, caption=f"Hasil {operation}")

    st.success("Pengolahan citra berhasil dilakukan!")

else:
    st.info("Silakan upload gambar X-Ray terlebih dahulu.")
