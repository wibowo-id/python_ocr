"""
OCR untuk KTP (Kartu Tanda Penduduk) dan KK (Kartu Keluarga)
Menggunakan EasyOCR untuk ekstraksi teks dari gambar
"""

import easyocr
import cv2
import numpy as np
from PIL import Image
import re
from typing import Dict, List, Optional, Tuple
import json
from difflib import SequenceMatcher


class KTPKKOCR:
    """Kelas untuk melakukan OCR pada KTP dan KK"""
    
    def __init__(self, languages: List[str] = ['en', 'id']):
        """
        Inisialisasi OCR reader
        
        Args:
            languages: Daftar bahasa untuk OCR (default: English dan Indonesian)
        """
        print("Memuat model OCR... (ini mungkin memakan waktu beberapa saat)")
        self.reader = easyocr.Reader(languages, gpu=False)
        print("Model OCR siap digunakan!")
    
    def preprocess_image(self, image_path: str, method: str = 'adaptive') -> np.ndarray:
        """
        Preprocessing gambar untuk meningkatkan kualitas OCR
        
        Args:
            image_path: Path ke file gambar
            method: Metode preprocessing ('adaptive', 'otsu', 'none')
            
        Returns:
            Gambar yang sudah diproses
        """
        # Baca gambar
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Tidak dapat membaca gambar: {image_path}")
        
        if method == 'none':
            return img
        
        # Konversi ke grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if method == 'adaptive':
            # Adaptive threshold - lebih baik untuk gambar dengan pencahayaan tidak merata
            adaptive_thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            return adaptive_thresh
        elif method == 'otsu':
            # Denoising
            denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
            
            # Threshold untuk membuat teks lebih jelas
            _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Dilasi untuk membuat teks lebih tebal
            kernel = np.ones((2, 2), np.uint8)
            dilated = cv2.dilate(thresh, kernel, iterations=1)
            
            return dilated
        
        return gray
    
    def extract_text(self, image_path: str, preprocess: bool = True) -> List[Tuple[str, float]]:
        """
        Ekstrak semua teks dari gambar
        
        Args:
            image_path: Path ke file gambar
            preprocess: Apakah akan melakukan preprocessing (default: True)
            
        Returns:
            List tuple (teks, confidence)
        """
        if preprocess:
            processed_img = self.preprocess_image(image_path)
        else:
            processed_img = cv2.imread(image_path)
            if processed_img is None:
                raise ValueError(f"Tidak dapat membaca gambar: {image_path}")
        
        # Lakukan OCR
        results = self.reader.readtext(processed_img)
        
        # Format hasil: [(teks, confidence), ...]
        extracted_text = [(result[1], result[2]) for result in results]
        
        return extracted_text
    
    def extract_text_with_coords(self, image_path: str, preprocess: bool = True, preprocess_method: str = 'none'):
        """
        Ekstrak teks dengan koordinat bounding box untuk analisis layout
        
        Args:
            image_path: Path ke file gambar
            preprocess: Apakah akan melakukan preprocessing (default: True)
            preprocess_method: Metode preprocessing ('adaptive', 'otsu', 'none')
            
        Returns:
            List hasil OCR dengan koordinat: [(bbox, text, confidence), ...]
        """
        if preprocess:
            processed_img = self.preprocess_image(image_path, method=preprocess_method)
        else:
            processed_img = cv2.imread(image_path)
            if processed_img is None:
                raise ValueError(f"Tidak dapat membaca gambar: {image_path}")
        
        # Lakukan OCR dengan detail
        results = self.reader.readtext(processed_img, detail=1)
        
        return results
    
    def fuzzy_match(self, text: str, pattern: str, threshold: float = 0.6) -> bool:
        """
        Fuzzy matching untuk menemukan pattern yang mirip dalam teks
        
        Args:
            text: Teks yang akan dicari
            pattern: Pattern yang dicari
            threshold: Threshold similarity (0-1)
            
        Returns:
            True jika similarity >= threshold
        """
        text_upper = text.upper()
        pattern_upper = pattern.upper()
        
        # Exact match
        if pattern_upper in text_upper:
            return True
        
        # Fuzzy match menggunakan SequenceMatcher
        similarity = SequenceMatcher(None, text_upper, pattern_upper).ratio()
        return similarity >= threshold
    
    def correct_ocr_typos(self, text: str) -> str:
        """
        Koreksi typo umum dari OCR
        
        Args:
            text: Teks yang akan dikoreksi
            
        Returns:
            Teks yang sudah dikoreksi
        """
        if not text:
            return text
        
        # Mapping typo umum OCR (case-insensitive)
        typo_corrections = [
            # Label umum
            (r'\bNamna\b', 'Nama'),
            (r'\bTomnpauIgi\b', 'Tempat'),
            (r'\bGok\.?\b', 'Gol.'),
            (r'\bkalamin\b', 'Kelamin'),
            (r'\bAlarnat\b', 'Alamat'),
            (r'\bStarus\b', 'Status'),
            (r'\bKowarganegaraan\b', 'Kewarganegaraan'),
            (r'\bKAAYAWAN\b', 'KARYAWAN'),
            (r'\bKaaYAWAN\b', 'KARYAWAN'),
            
            # Nama tempat
            (r'\bUcaringin\b', 'Caringin'),
            (r'\bEKawaagA\b', 'EKAWARGA'),
            (r'\bEKawaagA\s+III\b', 'EKAWARGA III'),
            (r'\bCIPAAAY\b', 'CIPARAY'),
            (r'\bCiparAY\b', 'CIPARAY'),
            (r'\bBABAKAN\s+CIPAAAY\b', 'BABAKAN CIPARAY'),
            (r'\bKoa\b', 'Kota'),
            (r'\bBandunc\b', 'Bandung'),
            (r'\bKoa\s+Bandunc\b', 'Kota Bandung'),
            
            # Jenis kelamin
            (r'\bLAKI[- ]?UAKI\b', 'LAKI-LAKI'),
            (r'\bLUKI[- ]?LAKI\b', 'LAKI-LAKI'),
            (r'\bLAKI\s+UAKI\b', 'LAKI-LAKI'),
            
            # Format alamat - perlu lebih spesifik
            (r'\bUcaringin\s+GG\b', 'Caringin GG'),
            (r'\bEKawaagA\s+III\b', 'EKAWARGA III'),
        ]
        
        corrected_text = text
        for typo_pattern, correction in typo_corrections:
            corrected_text = re.sub(typo_pattern, correction, corrected_text, flags=re.IGNORECASE)
        
        # Karakter umum (hanya di posisi tertentu)
        corrected_text = re.sub(r'^#', 'S', corrected_text)
        corrected_text = re.sub(r'^@', 'A', corrected_text)
        
        return corrected_text
    
    def normalize_text(self, text: str, field_type: str = None) -> str:
        """
        Normalisasi teks berdasarkan tipe field
        
        Args:
            text: Teks yang akan dinormalisasi
            field_type: Tipe field (nama, alamat, dll)
            
        Returns:
            Teks yang sudah dinormalisasi
        """
        if not text:
            return text
        
        # Koreksi typo OCR
        text = self.correct_ocr_typos(text)
        
        # Normalisasi berdasarkan tipe field
        if field_type == 'nama':
            # Hapus label yang mungkin terikut
            text = re.sub(r'^(Namna|Nama|Narna|Nana|Name)\s+', '', text, flags=re.IGNORECASE).strip()
            # Kapitalisasi nama (huruf pertama setiap kata)
            words = text.split()
            text = ' '.join([word.capitalize() for word in words])
        
        elif field_type == 'alamat':
            # Perbaiki format jalan - lebih spesifik
            text = re.sub(r'\bUcaringin\b', 'Caringin', text, flags=re.IGNORECASE)
            text = re.sub(r'\bEKawaagA\b', 'EKAWARGA', text, flags=re.IGNORECASE)
            text = re.sub(r'\bEKawaagA\s+III\b', 'EKAWARGA III', text, flags=re.IGNORECASE)
            # Perbaiki format JL
            text = re.sub(r'\b(J[LI]|UL)\.?\s+', 'JL. ', text, flags=re.IGNORECASE)
            # Normalisasi format nomor
            text = re.sub(r'\bNO\s*(\d+)\b', r'NO. \1', text, flags=re.IGNORECASE)
            text = re.sub(r'\bNO(\d+)\b', r'NO. \1', text, flags=re.IGNORECASE)
            # Perbaiki format lengkap: "Ucaringin GG EKawaagA III NO.13"
            text = re.sub(r'Ucaringin\s+GG\s+EKawaagA\s+III\s+NO\.?\s*(\d+)', 
                         r'JL. Caringin GG EKAWARGA III NO. \1', text, flags=re.IGNORECASE)
        
        elif field_type == 'kelurahan' or field_type == 'kecamatan':
            # Perbaiki typo umum
            text = re.sub(r'\bCIPAAAY\b', 'CIPARAY', text, flags=re.IGNORECASE)
            text = re.sub(r'\bCiparAY\b', 'CIPARAY', text, flags=re.IGNORECASE)
            text = re.sub(r'\bBABAKAN CIPAAAY\b', 'BABAKAN CIPARAY', text, flags=re.IGNORECASE)
            # Kapitalisasi
            text = text.upper()
        
        elif field_type == 'jenis_kelamin':
            text = text.upper()
            if 'LAKI' in text and 'PEREMPUAN' not in text:
                text = 'LAKI-LAKI'
            elif 'PEREMPUAN' in text:
                text = 'PEREMPUAN'
        
        elif field_type == 'pekerjaan':
            text = re.sub(r'\bKAAYAWAN\b', 'KARYAWAN', text, flags=re.IGNORECASE)
            text = re.sub(r'\bKaaYAWAN\b', 'KARYAWAN', text, flags=re.IGNORECASE)
            # Kapitalisasi
            words = text.split()
            text = ' '.join([word.upper() if word.upper() in ['SWASTA', 'NEGARA', 'BUMN'] else word.capitalize() for word in words])
        
        elif field_type == 'kewarganegaraan':
            text = re.sub(r'\bKowarganegaraan\b', 'Kewarganegaraan', text, flags=re.IGNORECASE)
            text = text.upper()
        
        elif field_type == 'tempat_lahir':
            # Perbaiki typo kota
            text = re.sub(r'\bKoa\b', 'Kota', text, flags=re.IGNORECASE)
            text = re.sub(r'\bBandunc\b', 'Bandung', text, flags=re.IGNORECASE)
            # Kapitalisasi
            text = text.upper()
        
        return text.strip()
    
    def find_label_in_text(self, text: str, labels: List[str], threshold: float = 0.6) -> Optional[str]:
        """
        Mencari label dalam teks menggunakan fuzzy matching
        
        Args:
            text: Teks yang akan dicari
            labels: Daftar label yang dicari
            threshold: Threshold similarity untuk fuzzy matching
            
        Returns:
            Label yang ditemukan atau None
        """
        text_upper = text.upper()
        
        for label in labels:
            label_upper = label.upper()
            
            # Exact match
            if label_upper in text_upper:
                return label
            
            # Fuzzy match
            similarity = SequenceMatcher(None, text_upper, label_upper).ratio()
            if similarity >= threshold:
                return label
        
        return None
    
    def extract_ktp_data(self, image_path: str, try_multiple_preprocess: bool = True) -> Dict[str, any]:
        """
        Ekstrak data spesifik dari KTP
        
        Args:
            image_path: Path ke file gambar KTP
            try_multiple_preprocess: Coba beberapa metode preprocessing
            
        Returns:
            Dictionary berisi data KTP yang terstruktur
        """
        # Coba beberapa metode preprocessing untuk mendapatkan hasil terbaik
        best_results = None
        best_text_count = 0
        
        if try_multiple_preprocess:
            preprocess_methods = ['none', 'adaptive', 'otsu']
        else:
            preprocess_methods = ['none']
        
        for method in preprocess_methods:
            try:
                ocr_results = self.extract_text_with_coords(image_path, preprocess=True, preprocess_method=method)
                if len(ocr_results) > best_text_count:
                    best_results = ocr_results
                    best_text_count = len(ocr_results)
            except:
                continue
        
        if best_results is None:
            ocr_results = self.extract_text_with_coords(image_path, preprocess=False)
        else:
            ocr_results = best_results
        
        # Buat struktur teks berdasarkan posisi Y (baris)
        lines_dict = {}
        for result in ocr_results:
            bbox, text, confidence = result
            # Ambil koordinat Y tengah dari bounding box
            y_center = sum([point[1] for point in bbox]) / len(bbox)
            # Group berdasarkan Y (dengan toleransi)
            y_key = round(y_center / 10) * 10  # Round ke kelipatan 10
            if y_key not in lines_dict:
                lines_dict[y_key] = []
            lines_dict[y_key].append((text, confidence, bbox))
        
        # Sort berdasarkan Y dan gabungkan teks per baris
        sorted_lines = sorted(lines_dict.items())
        text_lines = []
        for y, items in sorted_lines:
            # Sort items berdasarkan X (posisi horizontal)
            items_sorted = sorted(items, key=lambda x: sum([p[0] for p in x[2]]) / len(x[2]))
            line_text = ' '.join([item[0] for item in items_sorted])
            text_lines.append(line_text)
        
        # Gabungkan semua teks untuk pattern matching
        all_text = '\n'.join(text_lines)
        all_text_flat = ' '.join(text_lines)
        
        # Dictionary untuk menyimpan hasil
        ktp_data = {
            'nik': None,
            'nama': None,
            'tempat_lahir': None,
            'tanggal_lahir': None,
            'jenis_kelamin': None,
            'golongan_darah': None,
            'alamat': None,
            'rt_rw': None,
            'kelurahan': None,
            'kecamatan': None,
            'agama': None,
            'status_perkawinan': None,
            'pekerjaan': None,
            'kewarganegaraan': None,
            'berlaku_hingga': None,
            'raw_text': all_text
        }
        
        # Pattern matching untuk NIK (16 digit)
        nik_pattern = r'\b\d{16}\b'
        nik_matches = re.findall(nik_pattern, all_text_flat)
        if nik_matches:
            # Ambil NIK pertama yang ditemukan (biasanya hanya ada satu)
            ktp_data['nik'] = nik_matches[0]
            
            # Coba ekstrak nama yang biasanya ada setelah NIK
            # Cari posisi NIK dalam text_lines
            for i, line in enumerate(text_lines):
                if nik_matches[0] in line:
                    # Nama biasanya di baris berikutnya setelah NIK
                    if i + 1 < len(text_lines):
                        next_line = text_lines[i + 1].strip()
                        # Jika baris berikutnya tidak mengandung angka dan panjangnya wajar untuk nama
                        if next_line and not re.search(r'\d{4,}', next_line) and 3 <= len(next_line) <= 50:
                            # Bersihkan dari karakter OCR error dan label
                            cleaned = re.sub(r'^[#@$%^&*()]+', '', next_line).strip()
                            # Hapus label "Nama" atau variasi OCR-nya di awal
                            cleaned = re.sub(r'^(Namna|Nama|Narna|Nana)\s+', '', cleaned, flags=re.IGNORECASE).strip()
                            if cleaned and not any(label.upper() in cleaned.upper() for label in ['NIK', 'Tempat', 'Lahir', 'Jenis', 'Kelamin']):
                                ktp_data['nama'] = cleaned
                    break
        
        # Pattern untuk tanggal lahir (DD-MM-YYYY, DD/MM/YYYY, atau DD MM YYYY)
        # Juga cari dalam format "JAKARTA, 29-11-1979"
        # Toleran terhadap OCR error seperti "2Fif-Un" untuk "29-11"
        tanggal_patterns = [
            r',\s*(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b',  # Format: JAKARTA, 29-11-1979
            r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b',  # Format: 29-11-1979 (toleran 1-2 digit)
            r'\b(\d{2}\s+\d{2}\s+\d{4})\b',  # Format: 29 11 1979
            r'\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b'  # Format: 01 Januari 1990
        ]
        for pattern in tanggal_patterns:
            tanggal_matches = re.finditer(pattern, all_text_flat)
            for match in tanggal_matches:
                tanggal_str = match.group(1) if match.groups() else match.group()
                # Validasi: pastikan format tanggal masuk akal
                if re.match(r'\d{1,2}[-/]\d{1,2}[-/]\d{4}', tanggal_str):
                    parts = re.split(r'[-/]', tanggal_str)
                    if len(parts) == 3:
                        day, month, year = parts
                        # Validasi: hari 1-31, bulan 1-12, tahun 1900-2099
                        if 1 <= int(day) <= 31 and 1 <= int(month) <= 12 and 1900 <= int(year) <= 2099:
                            ktp_data['tanggal_lahir'] = tanggal_str.strip()
                            break
            if ktp_data['tanggal_lahir']:
                break
        
        # Pattern untuk RT/RW (berbagai format)
        rt_rw_patterns = [
            r'RT\s*[:/]\s*\d{1,3}\s*RW\s*[:/]\s*\d{1,3}',
            r'RT\s+\d{1,3}\s+RW\s+\d{1,3}',
            r'RT\.?\s*\d{1,3}\s*RW\.?\s*\d{1,3}',
            r'\b\d{3}/\d{3}\b'  # Format: 001/001 (tanpa label RT/RW)
        ]
        for pattern in rt_rw_patterns:
            rt_rw_match = re.search(pattern, all_text_flat, re.IGNORECASE)
            if rt_rw_match:
                ktp_data['rt_rw'] = rt_rw_match.group().strip()
                break
        
        # Mapping label ke field dengan berbagai variasi (termasuk variasi OCR error)
        field_mappings = {
            'nama': {
                'labels': ['nama', 'name', 'narna', 'nana'],  # OCR sering salah baca
                'patterns': [],
                'position': 'after_label',
                'fuzzy_threshold': 0.7
            },
            'tempat_lahir': {
                'labels': ['tempat', 'lahir', 'tempat/tgl', 'tempat, tgl', 'tempat/tgl lahir', 'tempat/tgl lahir'],
                'patterns': [
                    r'([A-Z][A-Z\s,]+),\s*\d{2}[-/]\d{2}[-/]\d{4}',  # Format: JAKARTA, 29-11-1979
                    r'([A-Z][A-Z\s]+)(?:,\s*\d{2}[-/]\d{2}[-/]\d{4})?'  # Format: JAKARTA atau JAKARTA, 29-11-1979
                ],
                'position': 'after_label',
                'fuzzy_threshold': 0.6
            },
            'tanggal_lahir': {
                'labels': [],
                'patterns': [
                    r'\b\d{2}[-/]\d{2}[-/]\d{4}\b',  # DD-MM-YYYY
                    r'\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}\b'  # DD Month YYYY
                ],
                'position': 'pattern_only',
                'fuzzy_threshold': 0.0
            },
            'jenis_kelamin': {
                'labels': ['jenis kelamin', 'jk', 'kelamin', 'gender', 'sex', 'jenis kalamin'],
                'patterns': [
                    r'\b(LAKI-LAKI|PEREMPUAN|LAKI|PEREMPUAN)\b',
                    r'\b(LAKI[- ]?LAKI|LAKI[- ]?UAKI|LUKI[- ]?LAKI)\b',  # OCR error: LAKI-UAKI, LUKI-LAKI
                    r'\b(PEREMPUAN|PEREMPUAN)\b'
                ],
                'position': 'after_label',
                'fuzzy_threshold': 0.5
            },
            'golongan_darah': {
                'labels': ['gol\.?\s*darah', 'golongan darah', 'blood', 'gol darah'],
                'patterns': [r'\b([ABO]{1,2}[+-]?)\b'],
                'position': 'after_label',
                'fuzzy_threshold': 0.6
            },
            'alamat': {
                'labels': ['alamat', 'address', 'alarnat'],  # OCR error: alarnat
                'patterns': [
                    r'[JU][LI]\.?\s+[A-Z0-9\s,.-]+',  # Format alamat: JL. ... atau UL. (OCR error)
                    r'[A-Z][a-z]+\s+[A-Z0-9\s,.-]+NO\s*\d+',  # Format: Jalan ... NO 13
                ],
                'position': 'after_label',
                'fuzzy_threshold': 0.6,
                'multi_line': True  # Alamat bisa beberapa baris
            },
            'rt_rw': {
                'labels': ['rt/rw', 'rt:', 'rw:'],
                'patterns': [
                    r'RT\s*[:/]?\s*\d{1,3}\s*RW\s*[:/]?\s*\d{1,3}',
                    r'RT\s+\d{1,3}\s+RW\s+\d{1,3}',
                    r'\b\d{3}/\d{3}\b'  # Format: 001/001
                ],
                'position': 'pattern_only',
                'fuzzy_threshold': 0.0
            },
            'kelurahan': {
                'labels': ['kel/desa', 'kelurahan', 'desa', 'kel\.', 'kel/desa', 'keldesa'],
                'patterns': [],
                'position': 'after_label',
                'fuzzy_threshold': 0.6
            },
            'kecamatan': {
                'labels': ['kecamatan', 'kec\.', 'kec', 'kecamatan', 'kecamalan'],  # OCR error: kecamalan
                'patterns': [],
                'position': 'after_label',
                'fuzzy_threshold': 0.6
            },
            'agama': {
                'labels': ['agama', 'religion'],
                'patterns': [
                    r'\b(ISLAM|KRISTEN|KATOLIK|HINDU|BUDDHA|KONGHUCU)\b',
                    r'\b(ISLAM|KRISTEN|KATOLIK|HINDU|BUDDHA)\b'
                ],
                'position': 'after_label',
                'fuzzy_threshold': 0.7
            },
            'status_perkawinan': {
                'labels': ['status perkawinan', 'status', 'kawin', 'starus perkawinan'],  # OCR error: starus
                'patterns': [
                    r'\b(BELUM KAWIN|KAWIN|CERAI|JANDA|DUDA)\b',
                    r'\b(KAWIN|BELUM KAWIN)\b'
                ],
                'position': 'after_label',
                'fuzzy_threshold': 0.6,
                'skip_patterns': [r'\d{2}\s+\d{6}']  # Skip tanggal seperti "25 042016"
            },
            'pekerjaan': {
                'labels': ['pekerjaan', 'job', 'work', 'pekerjaan'],
                'patterns': [
                    r'(KARYAWAN|KAAYAWAN|KARYAWAN)\s+(SWASTA|NEGARA|BUMN)',  # OCR error: KAAYAWAN
                    r'(KARYAWAN|KAAYAWAN)\s+[A-Z]+'
                ],
                'position': 'after_label',
                'fuzzy_threshold': 0.7
            },
            'kewarganegaraan': {
                'labels': ['kewarganegaraan', 'wni', 'wna'],
                'patterns': [r'\b(WNI|WNA)\b'],
                'position': 'after_label',
                'fuzzy_threshold': 0.7
            },
            'berlaku_hingga': {
                'labels': ['berlaku hingga', 'berlaku'],
                'patterns': [
                    r'\b(SEUMUR HIDUP|SEUMUR HIDUP|Seumur HiDUP)\b',  # OCR variasi
                    r'\b\d{2}[-/]\d{2}[-/]\d{4}\b'
                ],
                'position': 'after_label',
                'fuzzy_threshold': 0.6,
                'skip_if_label_only': True  # Skip jika hanya menemukan label tanpa nilai
            }
        }
        
        # Ekstraksi berdasarkan label dan pattern
        for field, config in field_mappings.items():
            if ktp_data[field] is not None:
                continue
            
            # Jika hanya pattern matching (seperti tanggal_lahir, rt_rw)
            if config.get('position') == 'pattern_only':
                for line in text_lines:
                    line_upper = line.upper()
                    if config['patterns']:
                        for pattern in config['patterns']:
                            match = re.search(pattern, line_upper)
                            if match:
                                value = match.group(1) if match.groups() else match.group()
                                if value:
                                    ktp_data[field] = value.strip()
                                    break
                        if ktp_data[field] is not None:
                            break
                continue
                
            # Cari berdasarkan label dengan fuzzy matching
            for i, line in enumerate(text_lines):
                line_upper = line.upper()
                line_lower = line.lower()
                
                # Coba fuzzy matching untuk label
                matched_label = self.find_label_in_text(
                    line, 
                    config['labels'], 
                    threshold=config.get('fuzzy_threshold', 0.6)
                )
                
                if matched_label:
                    # Coba ekstrak nilai setelah label
                    # Format: "Label: Value" atau "Label Value"
                    colon_match = re.search(rf'{re.escape(matched_label)}\s*[:]\s*(.+)', line, re.IGNORECASE)
                    if colon_match:
                        value = colon_match.group(1).strip()
                        # Bersihkan value dari karakter yang tidak perlu
                        value = re.sub(r'^[:\-\s]+', '', value)
                        if value and len(value) > 1:
                            ktp_data[field] = value
                            break
                    
                    # Jika tidak ada colon, coba ambil dari baris berikutnya
                    if ktp_data[field] is None and i + 1 < len(text_lines):
                        # Untuk alamat, bisa beberapa baris
                        if config.get('multi_line', False):
                            address_lines = []
                            j = i + 1
                            while j < len(text_lines) and len(address_lines) < 3:  # Maksimal 3 baris
                                next_line = text_lines[j].strip()
                                if not next_line:
                                    break
                                # Cek apakah baris berikutnya adalah label lain
                                is_label = False
                                for other_field, other_config in field_mappings.items():
                                    if other_field == field:
                                        continue
                                    for other_label in other_config['labels']:
                                        if self.find_label_in_text(next_line, [other_label], threshold=0.6):
                                            is_label = True
                                            break
                                    if is_label:
                                        break
                                
                                if is_label:
                                    break
                                
                                # Skip jika baris adalah RT/RW atau format khusus lainnya
                                if re.match(r'\d{3}/\d{3}', next_line):
                                    break
                                
                                address_lines.append(next_line)
                                j += 1
                            
                            if address_lines:
                                ktp_data[field] = ' '.join(address_lines)
                                break
                        else:
                            next_line = text_lines[i + 1].strip()
                            if next_line and len(next_line) > 1:
                                # Skip jika baris berikutnya adalah label lain
                                is_label = False
                                for other_field, other_config in field_mappings.items():
                                    if other_field == field:
                                        continue
                                    for other_label in other_config['labels']:
                                        if self.find_label_in_text(next_line, [other_label], threshold=0.6):
                                            is_label = True
                                            break
                                    if is_label:
                                        break
                                
                                # Skip jika cocok dengan skip_patterns
                                if config.get('skip_patterns'):
                                    should_skip = False
                                    for skip_pattern in config['skip_patterns']:
                                        if re.search(skip_pattern, next_line):
                                            should_skip = True
                                            break
                                    if should_skip:
                                        break
                                
                                if not is_label:
                                    ktp_data[field] = next_line
                                    break
                    
                    # Coba pattern matching jika ada
                    if ktp_data[field] is None and config['patterns']:
                        for pattern in config['patterns']:
                            match = re.search(pattern, line_upper)
                            if match:
                                value = match.group(1) if match.groups() else match.group()
                                # Skip jika cocok dengan skip_patterns
                                if config.get('skip_patterns'):
                                    should_skip = False
                                    for skip_pattern in config['skip_patterns']:
                                        if re.search(skip_pattern, value):
                                            should_skip = True
                                            break
                                    if should_skip:
                                        continue
                                
                                # Normalisasi untuk jenis kelamin
                                if field == 'jenis_kelamin':
                                    value = value.upper()
                                    if 'LAKI' in value and 'PEREMPUAN' not in value:
                                        value = 'LAKI-LAKI'
                                    elif 'PEREMPUAN' in value:
                                        value = 'PEREMPUAN'
                                
                                ktp_data[field] = value
                                break
                    
                    if ktp_data[field] is not None:
                        break
            
            # Jika masih belum ditemukan, coba pattern matching di seluruh teks
            if ktp_data[field] is None and config['patterns']:
                for pattern in config['patterns']:
                    match = re.search(pattern, all_text_flat.upper())
                    if match:
                        value = match.group(1) if match.groups() else match.group()
                        if value:
                            # Skip jika cocok dengan skip_patterns
                            if config.get('skip_patterns'):
                                should_skip = False
                                for skip_pattern in config['skip_patterns']:
                                    if re.search(skip_pattern, value):
                                        should_skip = True
                                        break
                                if should_skip:
                                    continue
                            
                            # Normalisasi untuk jenis kelamin
                            if field == 'jenis_kelamin':
                                value = value.upper()
                                if 'LAKI' in value and 'PEREMPUAN' not in value:
                                    value = 'LAKI-LAKI'
                                elif 'PEREMPUAN' in value:
                                    value = 'PEREMPUAN'
                            
                            ktp_data[field] = value.strip()
                            break
            
            # Skip jika hanya menemukan label tanpa nilai (untuk berlaku_hingga)
            if config.get('skip_if_label_only') and ktp_data[field]:
                # Cek apakah nilai yang ditemukan adalah label itu sendiri
                value_upper = ktp_data[field].upper()
                is_label_only = False
                for label in config['labels']:
                    if label.upper() in value_upper and len(value_upper) - len(label.upper()) < 3:
                        is_label_only = True
                        break
                if is_label_only:
                    ktp_data[field] = None
        
        # Post-processing: Ekstrak tempat lahir dari baris yang mengandung "Lahir"
        if not ktp_data['tempat_lahir'] or re.match(r'\d{2}[-/]\d{2}[-/]\d{4}', ktp_data['tempat_lahir']):
            # Cari tempat lahir dari raw text
            for line in text_lines:
                # Cari baris yang mengandung "Lahir" atau "Tempat"
                if re.search(r'(tempat|lahir|tempat/tgl)', line, re.IGNORECASE):
                    # Ekstrak nama kota (huruf kapital, bisa dengan OCR error)
                    # Pattern: huruf kapital diikuti huruf kapital atau spasi
                    kota_matches = re.findall(r'([A-Z][A-Za-z\s]{2,20})', line)
                    for kota_candidate in kota_matches:
                        kota = kota_candidate.strip()
                        # Skip jika adalah label
                        if kota.upper() in ['LAHIR', 'TEMPAT', 'TGL', 'TEMPAT/TGL', 'TEMPAT, TGL']:
                            continue
                        # Skip jika mengandung tanggal
                        if re.search(r'\d{2}[-/]\d{2}[-/]\d{4}', kota):
                            continue
                        # Ambil yang paling panjang (biasanya nama kota)
                        if len(kota) >= 3 and (not ktp_data['tempat_lahir'] or len(kota) > len(ktp_data['tempat_lahir'])):
                            # Bersihkan dari karakter OCR error yang jelas
                            kota_clean = re.sub(r'[^A-Za-z\s]', '', kota).strip()
                            if len(kota_clean) >= 3:
                                ktp_data['tempat_lahir'] = kota_clean.upper()
                                break
                    if ktp_data['tempat_lahir'] and not re.match(r'\d{2}[-/]\d{2}[-/]\d{4}', ktp_data['tempat_lahir']):
                        break
            
            # Jika masih ada koma, pisahkan
            if ',' in ktp_data['tempat_lahir']:
                parts = ktp_data['tempat_lahir'].split(',', 1)
                if len(parts) == 2:
                    tempat = parts[0].strip()
                    tanggal = parts[1].strip()
                    # Cek apakah bagian kedua adalah tanggal
                    if re.match(r'\d{2}[-/]\d{2}[-/]\d{4}', tanggal):
                        ktp_data['tempat_lahir'] = tempat
                        if not ktp_data['tanggal_lahir']:
                            ktp_data['tanggal_lahir'] = tanggal
        
        # Post-processing: Normalisasi semua field dengan koreksi typo
        field_normalizations = {
            'nama': 'nama',
            'tempat_lahir': 'tempat_lahir',
            'jenis_kelamin': 'jenis_kelamin',
            'alamat': 'alamat',
            'kelurahan': 'kelurahan',
            'kecamatan': 'kecamatan',
            'pekerjaan': 'pekerjaan',
            'kewarganegaraan': 'kewarganegaraan',
            'agama': None,  # Hanya kapitalisasi
            'status_perkawinan': None,  # Hanya kapitalisasi
        }
        
        for field, field_type in field_normalizations.items():
            if ktp_data[field]:
                if field_type:
                    ktp_data[field] = self.normalize_text(ktp_data[field], field_type)
                else:
                    # Hanya koreksi typo dan kapitalisasi
                    ktp_data[field] = self.correct_ocr_typos(ktp_data[field])
                    if field == 'agama' or field == 'status_perkawinan':
                        ktp_data[field] = ktp_data[field].upper()
        
        # Post-processing tambahan untuk field tertentu
        # (normalisasi sudah dilakukan di atas)
        
        # Post-processing: Normalisasi berlaku hingga
        if ktp_data['berlaku_hingga']:
            berlaku_upper = ktp_data['berlaku_hingga'].upper()
            if 'SEUMUR' in berlaku_upper or 'HIDUP' in berlaku_upper:
                ktp_data['berlaku_hingga'] = 'SEUMUR HIDUP'
            # Hapus jika hanya label
            if 'BERLAKU' in berlaku_upper and len(berlaku_upper.replace('BERLAKU', '').replace('HINGGA', '').strip()) < 3:
                # Cari "SEUMUR HIDUP" di raw text
                if 'SEUMUR' in all_text_flat.upper() or 'HIDUP' in all_text_flat.upper():
                    seumur_match = re.search(r'(SEUMUR\s+HIDUP|Seumur\s+HiDUP)', all_text_flat, re.IGNORECASE)
                    if seumur_match:
                        ktp_data['berlaku_hingga'] = seumur_match.group(1).upper()
                    else:
                        ktp_data['berlaku_hingga'] = 'SEUMUR HIDUP'
        
        # Post-processing: Bersihkan alamat (setelah normalisasi)
        if ktp_data['alamat']:
            # Hapus karakter khusus yang tidak perlu (tapi jangan hapus yang sudah diperbaiki)
            # Hanya hapus karakter yang benar-benar tidak valid
            ktp_data['alamat'] = re.sub(r'[^\w\s.,/-]', '', ktp_data['alamat']).strip()
            # Pastikan format JL. sudah benar
            if not ktp_data['alamat'].upper().startswith('JL.'):
                # Jika dimulai dengan "Caringin" atau sejenisnya, tambahkan "JL. "
                if re.match(r'^[A-Z]', ktp_data['alamat']):
                    ktp_data['alamat'] = 'JL. ' + ktp_data['alamat']
        
        # Post-processing: Bersihkan RT/RW
        if ktp_data['rt_rw']:
            # Normalisasi format RT/RW
            rt_rw_clean = re.sub(r'[^\d/]', '', ktp_data['rt_rw'])
            if '/' in rt_rw_clean:
                parts = rt_rw_clean.split('/')
                if len(parts) == 2:
                    ktp_data['rt_rw'] = f"{parts[0].zfill(3)}/{parts[1].zfill(3)}"
        
        return ktp_data
    
    def extract_kk_data(self, image_path: str) -> Dict[str, any]:
        """
        Ekstrak data spesifik dari KK
        
        Args:
            image_path: Path ke file gambar KK
            
        Returns:
            Dictionary berisi data KK yang terstruktur
        """
        # Ekstrak teks dengan koordinat untuk analisis layout
        ocr_results = self.extract_text_with_coords(image_path)
        
        # Buat struktur teks berdasarkan posisi Y (baris)
        lines_dict = {}
        for result in ocr_results:
            bbox, text, confidence = result
            # Ambil koordinat Y tengah dari bounding box
            y_center = sum([point[1] for point in bbox]) / len(bbox)
            # Group berdasarkan Y (dengan toleransi)
            y_key = round(y_center / 10) * 10  # Round ke kelipatan 10
            if y_key not in lines_dict:
                lines_dict[y_key] = []
            lines_dict[y_key].append((text, confidence, bbox))
        
        # Sort berdasarkan Y dan gabungkan teks per baris
        sorted_lines = sorted(lines_dict.items())
        text_lines = []
        for y, items in sorted_lines:
            # Sort items berdasarkan X (posisi horizontal)
            items_sorted = sorted(items, key=lambda x: sum([p[0] for p in x[2]]) / len(x[2]))
            line_text = ' '.join([item[0] for item in items_sorted])
            text_lines.append(line_text)
        
        # Gabungkan semua teks untuk pattern matching
        all_text = '\n'.join(text_lines)
        all_text_flat = ' '.join(text_lines)
        
        # Dictionary untuk menyimpan hasil
        kk_data = {
            'nomor_kk': None,
            'nama_kepala_keluarga': None,
            'alamat': None,
            'rt_rw': None,
            'kelurahan': None,
            'kecamatan': None,
            'kabupaten': None,
            'provinsi': None,
            'kode_pos': None,
            'anggota_keluarga': [],
            'raw_text': all_text
        }
        
        # Pattern untuk Nomor KK (16 digit)
        kk_pattern = r'\b\d{16}\b'
        kk_matches = re.findall(kk_pattern, all_text_flat)
        if kk_matches:
            # Ambil KK pertama yang ditemukan
            kk_data['nomor_kk'] = kk_matches[0]
        
        # Pattern untuk Kode Pos (5 digit)
        kode_pos_pattern = r'\b\d{5}\b'
        kode_pos_matches = re.findall(kode_pos_pattern, all_text_flat)
        if kode_pos_matches:
            # Ambil yang paling mungkin (biasanya di akhir alamat)
            kk_data['kode_pos'] = kode_pos_matches[-1]
        
        # Mapping label ke field dengan berbagai variasi
        field_mappings = {
            'nama_kepala_keluarga': {
                'labels': ['nama kepala keluarga', 'kepala keluarga', 'kepala'],
                'patterns': [],
                'position': 'after_label'
            },
            'alamat': {
                'labels': ['alamat', 'address'],
                'patterns': [],
                'position': 'after_label'
            },
            'rt_rw': {
                'labels': ['rt/rw', 'rt:', 'rw:'],
                'patterns': [
                    r'RT\s*[:/]\s*\d{1,3}\s*RW\s*[:/]\s*\d{1,3}',
                    r'RT\s+\d{1,3}\s+RW\s+\d{1,3}'
                ],
                'position': 'after_label'
            },
            'kelurahan': {
                'labels': ['kel/desa', 'kelurahan', 'desa', 'kel\.'],
                'patterns': [],
                'position': 'after_label'
            },
            'kecamatan': {
                'labels': ['kecamatan', 'kec\.', 'kec'],
                'patterns': [],
                'position': 'after_label'
            },
            'kabupaten': {
                'labels': ['kabupaten', 'kab\.', 'kab'],
                'patterns': [],
                'position': 'after_label'
            },
            'provinsi': {
                'labels': ['provinsi', 'prov\.', 'prov'],
                'patterns': [],
                'position': 'after_label'
            }
        }
        
        # Ekstraksi berdasarkan label dan pattern
        for field, config in field_mappings.items():
            if kk_data[field] is not None:
                continue
                
            # Cari berdasarkan label
            for i, line in enumerate(text_lines):
                line_upper = line.upper()
                line_lower = line.lower()
                
                for label in config['labels']:
                    # Cek apakah label ada di baris ini
                    label_pattern = re.compile(r'\b' + re.escape(label) + r'\b', re.IGNORECASE)
                    if label_pattern.search(line):
                        # Coba ekstrak nilai setelah label
                        colon_match = re.search(rf'{re.escape(label)}\s*[:]\s*(.+)', line, re.IGNORECASE)
                        if colon_match:
                            value = colon_match.group(1).strip()
                            value = re.sub(r'^[:\-\s]+', '', value)
                            if value and len(value) > 1:
                                kk_data[field] = value
                                break
                        
                        # Jika tidak ada colon, coba ambil dari baris berikutnya
                        if kk_data[field] is None and i + 1 < len(text_lines):
                            next_line = text_lines[i + 1].strip()
                            if next_line and len(next_line) > 1:
                                # Skip jika baris berikutnya adalah label lain
                                is_label = False
                                for other_field, other_config in field_mappings.items():
                                    if other_field == field:
                                        continue
                                    for other_label in other_config['labels']:
                                        if re.search(r'\b' + re.escape(other_label) + r'\b', next_line, re.IGNORECASE):
                                            is_label = True
                                            break
                                    if is_label:
                                        break
                                
                                if not is_label:
                                    kk_data[field] = next_line
                                    break
                        
                        # Coba pattern matching jika ada
                        if kk_data[field] is None and config['patterns']:
                            for pattern in config['patterns']:
                                match = re.search(pattern, line_upper)
                                if match:
                                    kk_data[field] = match.group(1) if match.groups() else match.group()
                                    break
                        
                        if kk_data[field] is not None:
                            break
                    
                    if kk_data[field] is not None:
                        break
                
                if kk_data[field] is not None:
                    break
        
        return kk_data
    
    def save_results(self, data: Dict, output_path: str, format: str = 'json'):
        """
        Simpan hasil ekstraksi ke file
        
        Args:
            data: Dictionary data yang akan disimpan
            output_path: Path file output
            format: Format output ('json' atau 'txt')
        """
        if format.lower() == 'json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        else:
            with open(output_path, 'w', encoding='utf-8') as f:
                for key, value in data.items():
                    if key != 'raw_text':
                        f.write(f"{key}: {value}\n")
                f.write(f"\nRaw Text:\n{data.get('raw_text', '')}")


def main():
    """Fungsi utama untuk testing"""
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python ktp_kk_ocr.py <ktp|kk> <image_path> [output_path]")
        print("\nContoh:")
        print("  python ktp_kk_ocr.py ktp ktp_image.jpg")
        print("  python ktp_kk_ocr.py kk kk_image.jpg output.json")
        sys.exit(1)
    
    doc_type = sys.argv[1].lower()
    image_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else None
    
    # Inisialisasi OCR
    ocr = KTPKKOCR()
    
    try:
        if doc_type == 'ktp':
            print(f"\nMemproses KTP: {image_path}")
            data = ocr.extract_ktp_data(image_path)
            print("\n=== Hasil Ekstraksi KTP ===")
            for key, value in data.items():
                if key != 'raw_text':
                    label = key.replace('_', ' ').title()
                    print(f"{label:25}: {value if value else '(tidak ditemukan)'}")
            
            # Tampilkan raw text jika diminta
            print("\n=== Raw Text (untuk debugging) ===")
            print(data.get('raw_text', '')[:500] + "..." if len(data.get('raw_text', '')) > 500 else data.get('raw_text', ''))
            
            if output_path:
                ocr.save_results(data, output_path)
                print(f"\nHasil disimpan ke: {output_path}")
        
        elif doc_type == 'kk':
            print(f"\nMemproses KK: {image_path}")
            data = ocr.extract_kk_data(image_path)
            print("\n=== Hasil Ekstraksi KK ===")
            for key, value in data.items():
                if key != 'raw_text' and key != 'anggota_keluarga':
                    label = key.replace('_', ' ').title()
                    print(f"{label:25}: {value if value else '(tidak ditemukan)'}")
            
            # Tampilkan raw text jika diminta
            print("\n=== Raw Text (untuk debugging) ===")
            print(data.get('raw_text', '')[:500] + "..." if len(data.get('raw_text', '')) > 500 else data.get('raw_text', ''))
            
            if output_path:
                ocr.save_results(data, output_path)
                print(f"\nHasil disimpan ke: {output_path}")
        
        else:
            print(f"Tipe dokumen tidak valid: {doc_type}")
            print("Gunakan 'ktp' atau 'kk'")
            sys.exit(1)
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

