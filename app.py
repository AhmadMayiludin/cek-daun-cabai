"""Cek Daun Cabai — klasifikasi 5 kondisi daun cabai rawit dan cabai merah (Streamlit).

Jalankan lokal:  streamlit run app.py
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models

DIR = Path(__file__).parent
KONDISI = ['sehat', 'keriting', 'bercak', 'kutu_kebul', 'menguning']
NAMA = {'sehat': 'Sehat', 'keriting': 'Keriting', 'bercak': 'Bercak', 'kutu_kebul': 'Kutu kebul', 'menguning': 'Menguning'}
KET = {'sehat': 'Daun tidak menunjukkan gejala keriting, bercak, serangan kutu kebul, maupun menguning.',
       'keriting': 'Daun mengeriting, keriput, atau menggulung. Dapat disebabkan thrips, kutu daun, tungau, atau virus.',
       'bercak': 'Daun memiliki bercak atau lesi, misalnya bercak daun Cercospora.',
       'kutu_kebul': 'Daun diserang kutu kebul (Bemisia tabaci); dapat muncul bercak dan embun jelaga hitam.',
       'menguning': 'Daun menguning; dapat disebabkan virus kuning atau kekurangan hara. Ini gejala, bukan diagnosis.'}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
INFO = json.loads((DIR / 'info_model.json').read_text(encoding='utf-8'))


def buat_model(nama):
    if nama == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, 5)
    elif nama == 'convnext_tiny':
        m = models.convnext_tiny(weights=None); m.classifier[2] = nn.Linear(m.classifier[2].in_features, 5)
    else:
        m = models.swin_t(weights=None); m.head = nn.Linear(m.head.in_features, 5)
    return m


@st.cache_resource(show_spinner='Memuat model...')
def muat(nama):
    m = buat_model(nama)
    sd = torch.load(DIR / 'models' / f'{nama}.pt', map_location='cpu')
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.eval()


def praproses(data):
    """Sama dengan data latih: orientasi EXIF -> RGB -> 224x224 bicubic -> JPEG q95 -> normalisasi ImageNet."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); im = Image.alpha_composite(bg, im)
    im = im.convert('RGB')
    kecil = im.resize((224, 224), Image.BICUBIC)
    b = io.BytesIO(); kecil.save(b, 'JPEG', quality=95); kecil = Image.open(b).convert('RGB')
    x = torch.from_numpy(np.asarray(kecil).copy()).permute(2, 0, 1).float() / 255
    return im, ((x - MEAN) / STD).unsqueeze(0)


st.set_page_config(page_title='Cek Daun Cabai', page_icon='🌶️', layout='centered')
st.title('Cek Daun Cabai')
st.caption('Klasifikasi kondisi daun cabai rawit dan cabai merah: sehat, keriting, bercak, kutu kebul, menguning.')

pilih = st.selectbox('Model', list(INFO), format_func=lambda k: f"{INFO[k]['nama']} ({INFO[k]['keluarga']})")
st.caption(f"Macro-F1 pada data uji: {100 * INFO[pilih]['macro_f1'][0]:.1f}% (rerata 3 seed, pembagian data bebas duplikat)")

with st.sidebar:
    st.header('Tentang')
    st.write('Website ini membandingkan dua arsitektur CNN (EfficientNet-B0, ConvNeXt-Tiny) dan satu Vision Transformer '
             '(Swin-Tiny) untuk mengenali kondisi daun cabai rawit dan cabai merah.')
    st.caption('Hasil hanya alat bantu pemeriksaan awal, bukan diagnosis penyakit.')

sumber = st.radio('Ambil foto dari', ['Unggah file', 'Kamera'], horizontal=True, label_visibility='collapsed')
f = st.file_uploader('Unggah foto daun cabai (JPG/PNG)', type=['jpg', 'jpeg', 'png']) if sumber == 'Unggah file' \
    else st.camera_input('Foto daun cabai dari dekat')
st.caption('Tips: foto satu daun dari dekat, cahaya cukup, daun memenuhi sebagian besar foto.')

if f is not None:
    try:
        im, x = praproses(f.getvalue())
    except Exception:
        st.error('Foto tidak bisa dibaca. Coba file JPG atau PNG lain.'); st.stop()
    model = muat(pilih)
    with torch.no_grad():
        t = time.perf_counter(); p = torch.softmax(model(x), 1)[0].numpy(); ms = (time.perf_counter() - t) * 1000
    k = KONDISI[int(p.argmax())]
    kiri, kanan = st.columns([1, 1.2])
    kiri.image(im, width=320)
    with kanan:
        st.subheader(NAMA[k])
        st.write(f"Keyakinan **{100 * p.max():.1f}%** · {INFO[pilih]['nama']} · {ms:.0f} ms")
        st.write(KET[k])
        if p.max() < 0.6:
            st.warning('Keyakinan model rendah. Coba foto ulang lebih dekat dan lebih terang.')
    st.markdown('**Peluang tiap kondisi**')
    for j in np.argsort(-p):
        st.progress(float(p[j]), text=f'{NAMA[KONDISI[j]]}: {100 * p[j]:.1f}%')
