import requests

# Ganti dengan URL Web App kamu
url = "https://script.google.com/macros/s/AKfycbwQwwTOS2NknJoG2jAB2JpXiy4AsjgCg6XBe9NkPHnkky0_XfvmPyoaFxaDEXKLqKE9-Q/exec"

# Data yang dikirim
data = {
    "hari": "Senin",
    "tanggal": "04-03-2026",
    "jam": "10:30",
    "pemotongan": "2",
    "jumlahAyam": "150"
}

try:
    response = requests.post(url, data=data)

    print("Status Code:", response.status_code)
    print("Response:", response.text)

except Exception as e:
    print("Terjadi error:", e)