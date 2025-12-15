import cv2
import numpy as np
import os
import random

# Input gambar, membaca file gambar 
potrait = cv2.imread("D:/Tugas Semester 3/PENGCIT/PENGCIT/potrait.jpeg")
land = cv2.imread("D:/Tugas Semester 3/PENGCIT/PENGCIT/landscape1.jpeg")

# Perkecil ukuran gambar agar proses lebih cepat
def resize_gbr(gbr, skala=0.5):
    tinggiBaru = int(gbr.shape[0] * skala)
    lebarBaru = int(gbr.shape[1] * skala)
    return cv2.resize(gbr, (lebarBaru, tinggiBaru))

potrait = resize_gbr(potrait)
land = resize_gbr(land)

# RGB → Grayscale untuk mengubah gambar menjadi citra abu abu
def rgb_ke_gray(gbr):
    h, w = gbr.shape[:2]
    gray = np.zeros((h, w), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            b, g, r = gbr[i, j]
            nilai = int(0.299*r + 0.587*g + 0.114*b)
            gray[i, j] = nilai
    return gray

gray_potrait = rgb_ke_gray(potrait)
gray_land = rgb_ke_gray(land)

# Salt & Pepper noise, untuk menambahkan noise titik hitam dan putih secara acak
def noise_sp(gbr, prob):
    h, w = gbr.shape[:2]
    out = gbr.copy()
    for i in range(h):
        for j in range(w):
            r = random.random()     
            if r < prob/2:          # menambahkan noise putih (salt)
                out[i, j] = 255
            elif r > 1 - prob/2:    # menambahkan noise hitam (pepper)
                out[i, j] = 0
    return out

# Gaussian, untuk menambahkan butiran halus
def rnd_gauss():
    u1 = random.random()
    u2 = random.random()
    return ((-2 * np.log(u1)) ** 0.5) * np.cos(2*np.pi*u2)

def noise_gauss(gbr, var):
    h, w = gbr.shape[:2]
    out = gbr.astype(float)
    sigma = var ** 0.5
    for i in range(h):
        for j in range(w):
            g = rnd_gauss() * sigma     #noise gaussian
            nilai = out[i, j] + g
            nilai = min(max(nilai, 0), 255)
            out[i, j] = nilai
    return out.astype(np.uint8)

# Mengambil nilai pixel dalam area 5 x 5 di sekitar titik tertentu
def ambilwindow(img, x, y):
    data = []
    for a in range(-2, 3):
        for b in range(-2, 3):
            px = x + a
            py = y + b
            if px < 0 or px >= img.shape[0] or py < 0 or py >= img.shape[1]:
                data.append(0)
            else:
                data.append(int(img[px, py]))
    return data

# Filter - filter untuk mengurangi noise
def mean_filter(img):
    tinggi, lebar = img.shape[:2]
    hasil = np.zeros_like(img)
    for i in range(tinggi):
        for j in range(lebar):
            win = ambilwindow(img, i, j)
            hasil[i, j] = sum(win) // 25
    return hasil

def median_filter(img):
    tinggi, lebar = img.shape[:2]
    hasil = np.zeros_like(img)
    for i in range(tinggi):
        for j in range(lebar):
            win = ambilwindow(img, i, j)
            hasil[i, j] = sorted(win)[12]
    return hasil

def min_filter(img):
    tinggi, lebar = img.shape[:2]
    hasil = np.zeros_like(img)
    for i in range(tinggi):
        for j in range(lebar):
            hasil[i, j] = min(ambilwindow(img, i, j))
    return hasil

def max_filter(img):
    tinggi, lebar = img.shape[:2]
    hasil = np.zeros_like(img)
    for i in range(tinggi):
        for j in range(lebar):
            hasil[i, j] = max(ambilwindow(img, i, j))
    return hasil

# MSE (Mean Squared Error) untuk mengukur seberapa jauh perbedaan antara gambar asli dan gambar hasil pemrosesan.
def mse_gray(img1, img2):
    h, w = img1.shape
    total = 0
    for i in range(h):
        for j in range(w):
            d = int(img1[i, j]) - int(img2[i, j])   # selisih pixel
            total += d*d
    return total / (h * w)

def mse_rgb(img1, img2):
    # menghitung rata rata MSE dari 3 channel
    return (
        mse_gray(img1[:,:,0], img2[:,:,0]) +
        mse_gray(img1[:,:,1], img2[:,:,1]) +
        mse_gray(img1[:,:,2], img2[:,:,2])
    ) / 3

# Output
os.makedirs("output_fix", exist_ok=True)

saltpepper_level = [0.02, 0.1]
gaussian_level = [10, 30]

gambar_set = {
    "potrait_rgb": potrait,
    "potrait_gray": gray_potrait,
    "land_rgb": land,
    "land_gray": gray_land
}

filter_set = {
    "mean": mean_filter,
    "median": median_filter,
    "min": min_filter,
    "max": max_filter
}

print("\n=== PROSES FILTER + PERHITUNGAN MSE DIMULAI ===\n")
total_file = 0

for nama, gbr in gambar_set.items():

    # Salt & Pepper
    for sp in saltpepper_level:

        if len(gbr.shape) == 2:  # Citra grayscale
            noisy = noise_sp(gbr, sp)
            for fname, ffun in filter_set.items():
                hasil = ffun(noisy)
                output_name = f"{nama}_sp{str(sp).replace('.','')}_{fname}.jpg"
                cv2.imwrite("output_fix/" + output_name, hasil)

                mse_val = mse_gray(gbr, hasil)
                print(output_name, "MSE =", mse_val)

                total_file += 1

        else:  # Citra rgb
            noisy = np.zeros_like(gbr)
            for c in range(3):
                noisy[:,:,c] = noise_sp(gbr[:,:,c], sp)

            for fname, ffun in filter_set.items():
                hasil = np.zeros_like(noisy)
                for c in range(3):
                    hasil[:,:,c] = ffun(noisy[:,:,c])

                output_name = f"{nama}_sp{str(sp).replace('.','')}_{fname}.jpg"
                cv2.imwrite("output_fix/" + output_name, hasil)

                mse_val = mse_rgb(gbr, hasil)
                print(output_name, "MSE =", mse_val)

                total_file += 1

    # Gaussian
    for g in gaussian_level:

        if len(gbr.shape) == 2:  # Citra grayscale
            noisy = noise_gauss(gbr, g)
            for fname, ffun in filter_set.items():
                hasil = ffun(noisy)
                output_name = f"{nama}_gs{g}_{fname}.jpg"
                cv2.imwrite("output_fix/" + output_name, hasil)

                mse_val = mse_gray(gbr, hasil)
                print(output_name, "MSE =", mse_val)

                total_file += 1

        else:  # Citra rgb
            noisy = np.zeros_like(gbr)
            for c in range(3):
                noisy[:,:,c] = noise_gauss(gbr[:,:,c], g)

            for fname, ffun in filter_set.items():
                hasil = np.zeros_like(noisy)
                for c in range(3):
                    hasil[:,:,c] = ffun(noisy[:,:,c])

                output_name = f"{nama}_gs{g}_{fname}.jpg"
                cv2.imwrite("output_fix/" + output_name, hasil)

                mse_val = mse_rgb(gbr, hasil)
                print(output_name, "MSE =", mse_val)

                total_file += 1

print("\n=== SELESAI ===")
print("Total file filter tersimpan:", total_file)