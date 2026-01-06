# OCR untuk KTP dan KK

Aplikasi OCR (Optical Character Recognition) untuk mengekstrak data dari KTP (Kartu Tanda Penduduk) dan KK (Kartu Keluarga) menggunakan Python.

## Fitur

- ✅ Ekstraksi teks dari gambar KTP dan KK
- ✅ Preprocessing gambar untuk meningkatkan akurasi OCR
- ✅ Ekstraksi data terstruktur (NIK, Nama, Alamat, dll)
- ✅ Mendukung bahasa Indonesia dan Inggris
- ✅ Export hasil ke format JSON atau TXT

## Instalasi

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. EasyOCR akan otomatis mendownload model saat pertama kali dijalankan

EasyOCR akan mendownload model bahasa Indonesia dan Inggris secara otomatis saat pertama kali digunakan. Pastikan koneksi internet tersedia.

## Penggunaan

### Command Line

#### Untuk KTP:
```bash
python ktp_kk_ocr.py ktp path/to/ktp_image.jpg
```

#### Untuk KK:
```bash
python ktp_kk_ocr.py kk path/to/kk_image.jpg
```

#### Dengan output file:
```bash
python ktp_kk_ocr.py ktp ktp_image.jpg hasil_ktp.json
python ktp_kk_ocr.py kk kk_image.jpg hasil_kk.json
```

### Python Script

```python
from ktp_kk_ocr import KTPKKOCR

# Inisialisasi OCR
ocr = KTPKKOCR()

# Ekstrak data KTP
ktp_data = ocr.extract_ktp_data('ktp_image.jpg')
print(ktp_data)

# Ekstrak data KK
kk_data = ocr.extract_kk_data('kk_image.jpg')
print(kk_data)

# Simpan hasil
ocr.save_results(ktp_data, 'hasil_ktp.json', format='json')
```

## Data yang Diekstrak

### KTP (Kartu Tanda Penduduk)
- NIK (Nomor Induk Kependudukan)
- Nama
- Tempat Lahir
- Tanggal Lahir
- Jenis Kelamin
- Golongan Darah
- Alamat
- RT/RW
- Kelurahan
- Kecamatan
- Agama
- Status Perkawinan
- Pekerjaan
- Kewarganegaraan
- Berlaku Hingga

### KK (Kartu Keluarga)
- Nomor KK
- Nama Kepala Keluarga
- Alamat
- RT/RW
- Kelurahan
- Kecamatan
- Kabupaten
- Provinsi
- Kode Pos
- Anggota Keluarga

## Tips untuk Hasil Terbaik

1. **Kualitas Gambar**: Gunakan gambar dengan resolusi tinggi (minimal 300 DPI)
2. **Pencahayaan**: Pastikan gambar tidak terlalu gelap atau terlalu terang
3. **Orientasi**: Pastikan gambar dalam orientasi yang benar (tidak terbalik)
4. **Fokus**: Pastikan teks dalam gambar jelas dan tidak blur
5. **Format**: Format yang didukung: JPG, PNG, BMP, TIFF

## Struktur Proyek

```
python_ocr/
├── ktp_kk_ocr.py      # Script utama OCR
├── requirements.txt    # Dependencies
└── README.md          # Dokumentasi
```

## Catatan

- Proses ekstraksi data menggunakan pattern matching, sehingga hasilnya mungkin perlu diverifikasi manual
- Akurasi OCR bergantung pada kualitas gambar input
- Model EasyOCR akan didownload otomatis saat pertama kali digunakan (~500MB)

## Troubleshooting

### Error: "Cannot find module 'easyocr'"
```bash
pip install easyocr
```

### Error: "Cannot read image"
- Pastikan path file gambar benar
- Pastikan format file didukung (JPG, PNG, BMP, TIFF)
- Pastikan file tidak corrupt

### Hasil OCR tidak akurat
- Coba tingkatkan kualitas gambar
- Pastikan gambar tidak blur
- Pastikan kontras teks dengan background cukup jelas

## License

MIT License

