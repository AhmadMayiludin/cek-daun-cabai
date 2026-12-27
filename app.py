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


@st.cache_resource(show_spinner='Memuat model...', max_entries=3)
def muat(nama, versi):
    """versi = waktu ubah berkas bobot, supaya model dimuat ulang kalau bobotnya diganti."""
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


def tebak(x):
    """Jalankan ketiga model pada satu foto -> {nama: (peluang, ms)}."""
    hasil = {}
    for nama in INFO:
        model = muat(nama, (DIR / 'models' / f'{nama}.pt').stat().st_mtime_ns)
        with torch.no_grad():
            t = time.perf_counter(); p = torch.softmax(model(x), 1)[0].numpy(); ms = (time.perf_counter() - t) * 1000
        hasil[nama] = (p, ms)
    return hasil


def batang(persen, warna='#1f6b3a'):
    return f'<div class="jalur"><div class="isi" style="width:{persen:.1f}%;background:{warna}"></div></div>'


def angka(v):
    return f'{v:.1f}'.replace('.', ',') + '%'


st.set_page_config(page_title='Cek Daun Cabai', page_icon='🌶️', layout='centered')
st.markdown("""<style>
.block-container{padding-top:3.2rem;padding-bottom:3rem;max-width:760px}
[data-testid="stImage"] img{max-height:380px;width:auto!important;max-width:100%;margin:0 auto;display:block}
@media(max-width:640px){[data-testid="stImage"] img{max-height:260px}}
.jalur{background:rgba(128,128,128,.2);border-radius:4px;height:8px;overflow:hidden;margin-top:6px}
.isi{height:100%;border-radius:4px}
.putusan{border-left:5px solid #1f6b3a;padding:2px 0 2px 16px;margin-bottom:12px}
.putusan.beda{border-color:#b7791f}
.putusan .kecil{font-size:.9rem;opacity:.75}
.putusan .besar{font-size:2rem;font-weight:700;line-height:1.25}
.baris{padding:10px 0;border-bottom:1px solid rgba(128,128,128,.25)}
.baris:last-child{border-bottom:0}
.atas{display:flex;justify-content:space-between;gap:12px}
.atas b{font-weight:600}.atas span{white-space:nowrap;font-variant-numeric:tabular-nums}
.redup{font-size:.85rem;opacity:.7}
</style>""", unsafe_allow_html=True)

st.title('Cek Daun Cabai')
st.write('Unggah foto daun cabai rawit atau cabai merah. Tiga model akan menebak kondisinya: '
         'sehat, keriting, bercak, kutu kebul, atau menguning.')

sumber = st.radio('Ambil foto dari', ['Unggah file', 'Kamera'], horizontal=True, label_visibility='collapsed')
f = st.file_uploader('Foto daun (JPG atau PNG)', type=['jpg', 'jpeg', 'png']) if sumber == 'Unggah file' \
    else st.camera_input('Foto daun dari dekat')

if f is None:
    st.info('**Agar hasilnya lebih baik:** foto satu daun saja, dari dekat, cahaya cukup, dan daun memenuhi sebagian besar foto.')
else:
    try:
        im, x = praproses(f.getvalue())
    except Exception:
        st.error('Foto tidak bisa dibaca. Coba file JPG atau PNG lain.'); st.stop()
    with st.spinner('Memeriksa foto...'):
        hasil = tebak(x)
    jawab = {n: KONDISI[int(p.argmax())] for n, (p, _) in hasil.items()}
    suara = [list(jawab.values()).count(k) for k in KONDISI]
    k, n_setuju = KONDISI[int(np.argmax(suara))], max(suara)

    st.divider()
    kiri, kanan = st.columns([1, 1.25], gap='medium')
    kiri.image(im, width='stretch')
    with kanan:
        if n_setuju == 1:
            st.markdown('<div class="putusan beda"><div class="kecil">Ketiga model memberi jawaban berbeda</div>'
                        '<div class="besar">Belum bisa disimpulkan</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="putusan {"" if n_setuju == 3 else "beda"}"><div class="kecil">'
                        f'{"Ketiga model" if n_setuju == 3 else "2 dari 3 model"} menjawab</div>'
                        f'<div class="besar">{NAMA[k]}</div></div>', unsafe_allow_html=True)
            st.write(KET[k])
        st.markdown(''.join(
            f'<div class="baris"><div class="atas"><b>{INFO[n]["nama"]}</b><span>{NAMA[jawab[n]]} · {angka(100 * p.max())}</span></div>'
            f'{batang(100 * p.max(), "#1f6b3a" if jawab[n] == k and n_setuju > 1 else "#b7791f")}</div>'
            for n, (p, _) in hasil.items()), unsafe_allow_html=True)
    if n_setuju < 3 or min(p.max() for p, _ in hasil.values()) < 0.6:
        st.warning('Hasilnya belum meyakinkan. Coba foto ulang satu daun saja, lebih dekat dan lebih terang.')

    with st.expander('Lihat peluang semua kondisi'):
        for tab, n in zip(st.tabs([INFO[n]['nama'] for n in hasil]), hasil):
            p, ms = hasil[n]
            tab.markdown(''.join(
                f'<div class="baris"><div class="atas"><span>{NAMA[KONDISI[j]]}</span><span>{angka(100 * p[j])}</span></div>{batang(100 * p[j])}</div>'
                for j in np.argsort(-p)) + f'<div class="redup">Waktu proses {ms:.0f} ms</div>', unsafe_allow_html=True)
    st.caption('Persentase adalah keyakinan model untuk foto ini, bukan akurasi. '
               'Hasil hanya untuk pemeriksaan awal, bukan diagnosis penyakit.')

st.divider()
with st.expander('Tentang model'):
    st.write('Aplikasi ini membandingkan dua model CNN (EfficientNet-B0 dan ConvNeXt-Tiny) dengan satu Vision Transformer (Swin-Tiny).')
    st.table({'Model': [v['nama'] for v in INFO.values()], 'Jenis': [v['keluarga'] for v in INFO.values()],
              'Macro-F1 data uji': [angka(100 * v['macro_f1'][0]) for v in INFO.values()]})
    st.caption('Macro-F1 diukur pada 1.137 foto uji dari satu kali pelatihan di Google Colab. Data uji dipisahkan dari data latih, termasuk foto yang mirip.')
