import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from PIL import Image
from collections import Counter
import numpy as np

# --- CONFIGURATION ---
CSV_PATH = r"D:\Islington College Files\Masters\Neural Network\CourseWork\Data\cleaned_multimodal_data.csv"
IMAGE_DIR = r"D:\Islington College Files\Masters\Neural Network\CourseWork\Data\book_images"
OUTPUT_DIR = "eda_results"

# Create output folder if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def perform_eda():
    # Load the dataset
    df = pd.read_csv(CSV_PATH)
    
    print("--- Starting EDA ---")

    # 1. Label Distribution (Genres)
    # Since Genres are strings representing lists, we convert them
    df['genre_list'] = df['Genres'].apply(eval)
    all_genres = [genre for sublist in df['genre_list'] for genre in sublist]
    genre_counts = Counter(all_genres)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(genre_counts.keys())[:15], y=list(genre_counts.values())[:15])
    plt.title("Top 15 Genre Distribution")
    plt.xticks(rotation=45)
    plt.savefig(os.path.join(OUTPUT_DIR, "genre_distribution.png"))
    plt.close()

    # 2. Text Analysis: Description Length
    df['desc_word_count'] = df['Description'].apply(lambda x: len(str(x).split()))
    plt.figure(figsize=(10, 5))
    sns.histplot(df['desc_word_count'], bins=30, kde=True, color='skyblue')
    plt.title("Distribution of Description Word Counts")
    plt.savefig(os.path.join(OUTPUT_DIR, "text_length_distribution.png"))
    plt.close()

    # 3. Image Analysis: Aspect Ratios and Sizes
    widths, heights = [], []
    for img_file in df['image_file'][:100]: # Sample 100 for speed
        try:
            with Image.open(os.path.join(IMAGE_DIR, img_file)) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception as e:
            continue

    plt.figure(figsize=(8, 6))
    plt.scatter(widths, heights, alpha=0.5)
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.title("Image Dimensions Scatter Plot")
    plt.savefig(os.path.join(OUTPUT_DIR, "image_dimensions.png"))
    plt.close()

    # 4. Correlation: Genre Count vs Rating
    df['genre_count'] = df['genre_list'].apply(len)
    plt.figure(figsize=(8, 5))
    sns.regplot(x='genre_count', y='Avg_Rating', data=df)
    plt.title("Genre Count vs Average Rating")
    plt.savefig(os.path.join(OUTPUT_DIR, "genre_vs_rating.png"))
    plt.close()

    # 5. Missing Data Check
    plt.figure(figsize=(10, 4))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
    plt.title("Missing Data Heatmap")
    plt.savefig(os.path.join(OUTPUT_DIR, "missing_data.png"))
    plt.close()

    print(f"EDA Complete. Results saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    perform_eda()