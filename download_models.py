import requests
import os

def download_file(url, save_path):
    print(f"Downloading {url} to {save_path}...")
    try:
        r = requests.get(url, allow_redirects=True)
        r.raise_for_status()
        with open(save_path, 'wb') as f:
            f.write(r.content)
        print("Done.")
    except Exception as e:
        print(f"Failed to download {url}: {e}")

if __name__ == "__main__":
    if not os.path.exists("face_detector"):
        os.makedirs("face_detector")

    files = {
        "face_detector/deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        "face_detector/res10_300x300_ssd_iter_140000.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    }

    for path, url in files.items():
        if not os.path.exists(path):
            download_file(url, path)
        else:
            print(f"{path} already exists. Skipping.")
