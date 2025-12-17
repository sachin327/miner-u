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
            # Iterate over results
            for doc_name, val in data.get("results", {}).items():
                print(f"Document: {doc_name}")
                if "full_content" in val:
                    content = val["full_content"]
                    print(f"  Full content length: {len(content)}")
                    print(f"  Content snippet: {content[:100]}...")
                    if "![" in content:
                        print("  Verified: Image placeholders found in content.")
                    else:
                        print(
                            "  Warning: No image placeholders found (maybe no images extracted?)."
                        )

                if "blocks" in val:
                    print(f"  Blocks count: {len(val['blocks'])}")
                    # Check first block
                    if val["blocks"]:
                        print(f"  First block type: {val['blocks'][0].get('type')}")
                else:
                    print(f"  Raw result keys: {val.keys()}")

                # Check backend metadata
            print(f"Backend: {data.get('backend')}")

        else:
            print("Error:", response.text)
    except Exception as e:
        print(f"Request failed: {e}")


if __name__ == "__main__":
    test_extract()
