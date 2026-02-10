import urllib.request
import zipfile
import os

url = "https://universe.roboflow.com/ds/4b0WIT1fjK?key=MybwSMes7Z"
zip_path = "roboflow.zip"
extract_dir = "data/roboflow_dataset"

print(f"Downloading from {url}...")
# Mimic a browser user agent just in case
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as response, open(zip_path, 'wb') as out_file:
    data = response.read()
    out_file.write(data)

print("Download complete. Extracting...")
os.makedirs(extract_dir, exist_ok=True)
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print("Extraction complete.")
os.remove(zip_path)
print("Cleaned up zip file.")
