"""
Contoh penggunaan OCR untuk KTP dan KK
"""

from ktp_kk_ocr import KTPKKOCR
import os


def contoh_ktp():
    """Contoh ekstraksi data KTP"""
    print("=" * 50)
    print("Contoh: Ekstraksi Data KTP")
    print("=" * 50)
    
    # Inisialisasi OCR
    ocr = KTPKKOCR()
    
    # Ganti dengan path gambar KTP Anda
    ktp_image = "ktp_sample.jpg"
    
    if not os.path.exists(ktp_image):
        print(f"File {ktp_image} tidak ditemukan.")
        print("Silakan ganti dengan path gambar KTP yang valid.")
        return
    
    try:
        # Ekstrak data
        ktp_data = ocr.extract_ktp_data(ktp_image)
        
        # Tampilkan hasil
        print("\n=== Data KTP yang Diekstrak ===")
        for key, value in ktp_data.items():
            if key != 'raw_text':
                print(f"{key.replace('_', ' ').title()}: {value}")
        
        # Simpan ke file
        output_file = "hasil_ktp.json"
        ocr.save_results(ktp_data, output_file, format='json')
        print(f"\nHasil disimpan ke: {output_file}")
        
    except Exception as e:
        print(f"Error: {e}")


def contoh_kk():
    """Contoh ekstraksi data KK"""
    print("\n" + "=" * 50)
    print("Contoh: Ekstraksi Data KK")
    print("=" * 50)
    
    # Inisialisasi OCR
    ocr = KTPKKOCR()
    
    # Ganti dengan path gambar KK Anda
    kk_image = "kk_sample.jpg"
    
    if not os.path.exists(kk_image):
        print(f"File {kk_image} tidak ditemukan.")
        print("Silakan ganti dengan path gambar KK yang valid.")
        return
    
    try:
        # Ekstrak data
        kk_data = ocr.extract_kk_data(kk_image)
        
        # Tampilkan hasil
        print("\n=== Data KK yang Diekstrak ===")
        for key, value in kk_data.items():
            if key != 'raw_text' and key != 'anggota_keluarga':
                print(f"{key.replace('_', ' ').title()}: {value}")
        
        # Simpan ke file
        output_file = "hasil_kk.json"
        ocr.save_results(kk_data, output_file, format='json')
        print(f"\nHasil disimpan ke: {output_file}")
        
    except Exception as e:
        print(f"Error: {e}")


def contoh_ekstraksi_teks_sederhana():
    """Contoh ekstraksi teks sederhana tanpa struktur"""
    print("\n" + "=" * 50)
    print("Contoh: Ekstraksi Teks Sederhana")
    print("=" * 50)
    
    # Inisialisasi OCR
    ocr = KTPKKOCR()
    
    # Ganti dengan path gambar Anda
    image_path = "sample_image.jpg"
    
    if not os.path.exists(image_path):
        print(f"File {image_path} tidak ditemukan.")
        print("Silakan ganti dengan path gambar yang valid.")
        return
    
    try:
        # Ekstrak semua teks
        text_results = ocr.extract_text(image_path)
        
        print("\n=== Teks yang Diekstrak ===")
        for text, confidence in text_results:
            print(f"Teks: {text} (Confidence: {confidence:.2f})")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    # Jalankan contoh-contoh
    contoh_ktp()
    contoh_kk()
    contoh_ekstraksi_teks_sederhana()

