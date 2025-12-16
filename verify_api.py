import requests
import time
import os


def test_extract():
    # Wait for server to start
    time.sleep(5)

    url = "http://127.0.0.1:8000/extract"

    # Needs a local file for testing local path support
    # We can use the logo we downloaded earlier if it persists, or download one now.
    # Actually, we can just use a dummy file or try to find one.
    # We'll rely on the URL test primarily but add a local path if we had one.
    # Let's create a dummy text file dressed as image? No, needs to be image.
    # I'll enable the URL test.

    payload = {
        "inputs": [
            "https://raw.githubusercontent.com/opendatalab/MinerU/master/docs/images/logo.png"
        ]
    }

    # If we have a local file
    local_img = "test_image.jpg"
    if os.path.exists(local_img):
        payload["inputs"].append(os.path.abspath(local_img))

    try:
        response = requests.post(url, json=payload)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print("Response keys:", data.keys())
            results = data.get("results", {})
            for key, val in results.items():
                print(f"Document: {key}")
                print(f"  Text length: {len(val.get('text', ''))}")
                print(f"  Images count: {len(val.get('images', {}))}")
                print(
                    f"  Layout keys: {val.get('layout', {}).keys() if val.get('layout') else 'None'}"
                )
                print(f"  Content list items: {len(val.get('content_list', []))}")

                # Check storage persistence
                storage_path = val.get("storage_path")
                if storage_path and os.path.exists(storage_path):
                    print(f"  Storage path exists: {storage_path}")
                    files = os.listdir(storage_path)
                    print(f"  Files in storage: {len(files)} (Should be images only)")
                    non_images = [
                        f
                        for f in files
                        if not f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                    ]
                    if non_images:
                        print(f"  WARNING: Found non-image files: {non_images}")
                    else:
                        print("  Verified: Only images in storage.")
                else:
                    print(f"  Storage path not found or empty: {storage_path}")

        else:
            print("Error:", response.text)
    except Exception as e:
        print(f"Request failed: {e}")


if __name__ == "__main__":
    test_extract()
