import pandas as pd
import requests
import os
import time
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# --- CONFIG ---
CSV_PATH = r"D:\Islington College Files\Masters\Neural Network\CourseWork\Data\BooksGenre\goodreads_data.csv"
SAVE_DIR = r"D:\Islington College Files\Masters\Neural Network\CourseWork\Data\BooksGenre\book_images"
MAX_WORKERS = 2  # Lowered slightly to avoid API blocks

df = pd.read_csv(CSV_PATH)

# def download_robust(row_data):
#     index, row = row_data
#     file_path = os.path.join(SAVE_DIR, f"{index}.jpg")

#     if os.path.exists(file_path):
#         return "Already Exists"

#     query = f"intitle:{row['Book']} inauthor:{row['Author']}"
#     url = f"https://www.googleapis.com/books/v1/volumes?q={query}"

#     try:
#         response = requests.get(url, timeout=10)
        
#         if response.status_code == 429:
#             return "Rate Limited (Too fast)"
            
#         data = response.json()
#         if 'items' in data:
#             # Check for different image sizes
#             volume_info = data['items'][0]['volumeInfo']
#             if 'imageLinks' in volume_info:
#                 # Prefer 'thumbnail' as it is the most common
#                 img_url = volume_info['imageLinks'].get('thumbnail')
#                 if img_url:
#                     img_res = requests.get(img_url.replace("http://", "https://"), timeout=15)
#                     with open(file_path, 'wb') as f:
#                         f.write(img_res.content)
#                     return "Success"
#         return "No Image Found"
#     except Exception as e:
#         return f"Error: {str(e)}"

# def run_retry():
#     tasks = list(df.iterrows())
#     print(f"Retrying remaining downloads...")
    
#     results = {"Success": 0, "No Image Found": 0, "Error": 0, "Already Exists": 0}
    
#     with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#         outcomes = list(tqdm(executor.map(download_robust, tasks), total=len(tasks)))
        
#         for o in outcomes:
#             if "Error" in o: results["Error"] += 1
#             elif o in results: results[o] += 1

#     print("\n--- FINAL REPORT ---")
#     for key, val in results.items():
#         print(f"{key}: {val}")

# if __name__ == "__main__":
#     run_retry()
    
    
    
    
    
    
    

# Create a final cleaned CSV
df = pd.read_csv(CSV_PATH)

# Add a column for the expected image name
df['image_file'] = df.index.map(lambda x: f"{x}.jpg")

# Check which files actually exist in your folder
def check_exists(filename):
    return os.path.exists(os.path.join(SAVE_DIR, filename))

df['exists'] = df['image_file'].apply(check_exists)

# Keep only the rows where the image was successfully downloaded
final_df = df[df['exists'] == True].copy()
final_df.to_csv("cleaned_multimodal_data.csv", index=False)

print(f"Final dataset size: {len(final_df)} rows")