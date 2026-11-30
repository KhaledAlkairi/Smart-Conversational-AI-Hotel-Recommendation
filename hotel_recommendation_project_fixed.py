import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

# Automatic directory resolution for VS Code
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 1. DIRECT LOADER FOR CLEAN CSV DATASETS
# ==============================================================================
def find_file(candidates):
    for name in candidates:
        path = os.path.join(BASE_DIR, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"None of these files were found in {BASE_DIR}: {candidates}")


def load_clean_project_data():
    details_path = find_file(["Hotel_details_clean.csv", "Hotel_details_clean_2.csv"])
    rooms_path = find_file(["Hotel_Room_attributes_clean.csv", "Hotel_Room_attributes_clean_2.csv"])
    prices_path = find_file(["hotels_RoomPrice_clean.csv", "hotels_RoomPrice_clean2.csv"])

    print("[1/4] Loading clean CSV datasets...")
    df_details = pd.read_csv(details_path, low_memory=False)

    room_cols = ["hotelcode", "roomtype", "roomamenities"]
    df_rooms = pd.read_csv(
        rooms_path,
        usecols=lambda c: c.strip().lower() in room_cols,
        low_memory=False
    )

    price_cols = [
        "hotelcode", "los", "guests", "roomtype", "onsiterate",
        "netrate", "currency", "maxoccupancy", "ispromo", "discount", "mealinclusiontype"
    ]
    df_prices = pd.read_csv(
        prices_path,
        usecols=lambda c: c.strip().lower() in price_cols,
        low_memory=False
    )

    df_details.columns = df_details.columns.str.strip().str.lower()
    df_rooms.columns = df_rooms.columns.str.strip().str.lower()
    df_prices.columns = df_prices.columns.str.strip().str.lower()

    df_details["hotelid"] = pd.to_numeric(df_details["hotelid"], errors="coerce").astype("Int64")
    df_rooms["hotelcode"] = pd.to_numeric(df_rooms["hotelcode"], errors="coerce").astype("Int64")
    df_prices["hotelcode"] = pd.to_numeric(df_prices["hotelcode"], errors="coerce").astype("Int64")

    for col in ["onsiterate", "netrate", "maxoccupancy", "discount", "guests", "los"]:
        if col in df_prices.columns:
            df_prices[col] = pd.to_numeric(df_prices[col], errors="coerce")

    return df_details, df_rooms, df_prices


# ==============================================================================
# 2. COLLABORATIVE FILTERING (NEIGHBORHOOD QUALITY SCORING)
# ==============================================================================
def compute_collaborative_scores(df_hotels):
    """
    Uses Nearest Neighbors (Cosine Similarity on standardized hotel quality features)
    to compute a Collaborative Filtering quality score for each hotel.
    """
    print("[2/4] Running Collaborative Filtering model...")
    df_h = df_hotels.drop_duplicates(subset=["hotelid"]).reset_index(drop=True).copy()

    candidate_cols = [
        "starrating", "cleanliness", "comfort", "facilities",
        "staff", "location", "value", "latitude", "longitude"
    ]
    feature_cols = [c for c in candidate_cols if c in df_h.columns]

    if len(df_h) <= 1 or len(feature_cols) == 0:
        df_h["collab_score"] = df_h.get("starrating", 3.0) / 5.0
        return df_h[["hotelid", "collab_score"]]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_h[feature_cols].fillna(0))
    normed = normalize(scaled)

    n_neighbors = min(6, len(df_h))
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", algorithm="kd_tree")
    knn.fit(normed)
    _, indices = knn.kneighbors(normed)

    ratings = pd.to_numeric(df_h["starrating"], errors="coerce").fillna(3.0).values
    if n_neighbors > 1:
        df_h["collab_score"] = ratings[indices[:, 1:]].mean(axis=1) / 5.0
    else:
        df_h["collab_score"] = ratings / 5.0

    return df_h[["hotelid", "collab_score"]]


# ==============================================================================
# 3. NLP / LLM CONVERSATIONAL PROMPT EXTRACTOR
# ==============================================================================
def parse_user_prompt_nlp(user_prompt, available_features, available_cities):
    """
    Extracts structured user constraints from natural language:
    - Destination city
    - Requested room amenities
    - Meal preference (e.g., breakfast)
    - Guest count
    - Maximum nightly budget (e.g., "under $300" or "max 150")
    """
    prompt_lower = user_prompt.lower()
    tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", prompt_lower))
    stop_words = {
        "with", "rooms", "room", "hotel", "hotels", "want", "looking", "need",
        "please", "have", "that", "from", "free", "access", "service", "all",
        "under", "below", "less", "than", "budget", "night", "guests", "people"
    }
    keywords = [w for w in tokens if len(w) > 3 and w not in stop_words]

    matched_amenities = [
        feat for feat in available_features
        if any(re.search(rf"\b{re.escape(kw)}\b", feat.lower()) for kw in keywords)
    ]

    detected_city = None
    for c in available_cities:
        if isinstance(c, str) and c.lower() != "unknown":
            if re.search(rf"\b{re.escape(c.lower())}\b", prompt_lower):
                detected_city = c
                break

    max_price = None
    price_match = re.search(r"(?:under|below|max|less than|budget(?: of)?)\s*\$?(\d+(?:\.\d+)?)", prompt_lower)
    if price_match:
        max_price = float(price_match.group(1))

    guests = None
    guest_match = re.search(r"(\d+)\s*(?:guests?|people|adults?|persons?)", prompt_lower)
    if guest_match:
        guests = int(guest_match.group(1))

    wants_breakfast = any(w in prompt_lower for w in ["breakfast", "meal", "dining"])

    return {
        "city": detected_city,
        "extracted_amenities": matched_amenities if matched_amenities else ["air conditioning", "free wi-fi in all rooms!"],
        "max_price": max_price,
        "guests": guests,
        "wants_breakfast": wants_breakfast
    }


# ==============================================================================
# 4. BUILD HYBRID RECOMMENDATION SYSTEM (CONTENT + COLLABORATIVE + PRICING)
# ==============================================================================
df_details, df_rooms, df_prices = load_clean_project_data()
df_collab = compute_collaborative_scores(df_details)

print("[3/4] Merging clean hotel details, room attributes, and room prices...")

df_prices["roomtype_clean"] = df_prices["roomtype"].astype(str).str.strip().str.lower()
price_summary = (
    df_prices.dropna(subset=["hotelcode", "onsiterate"])
    .groupby(["hotelcode", "roomtype_clean"], as_index=False)
    .agg(
        room_price=("onsiterate", "median"),
        currency=("currency", "first"),
        max_occupancy=("maxoccupancy", "max"),
        discount=("discount", "max"),
        meal_included=("mealinclusiontype", lambda s: next((x for x in s if str(x).lower() != "unknown"), "Room Only"))
    )
)

df_merged = pd.merge(
    df_rooms,
    df_details[["hotelid", "hotelname", "city", "country", "starrating"]].drop_duplicates(subset=["hotelid"]),
    left_on="hotelcode",
    right_on="hotelid",
    how="inner"
)
df_merged = pd.merge(df_merged, df_collab, on="hotelid", how="left")

df_merged["roomtype_clean"] = df_merged["roomtype"].astype(str).str.strip().str.lower()
df_merged = pd.merge(
    df_merged,
    price_summary,
    on=["hotelcode", "roomtype_clean"],
    how="left"
)

hotel_avg_price = (
    df_prices.dropna(subset=["hotelcode", "onsiterate"])
    .groupby("hotelcode", as_index=False)
    .agg(hotel_median_price=("onsiterate", "median"), hotel_currency=("currency", "first"))
)
df_merged = pd.merge(df_merged, hotel_avg_price, on="hotelcode", how="left")
df_merged["room_price"] = df_merged["room_price"].fillna(df_merged["hotel_median_price"])
df_merged["currency"] = df_merged["currency"].fillna(df_merged["hotel_currency"]).fillna("USD")
df_merged["meal_included"] = df_merged["meal_included"].fillna("Room Only")
df_merged["max_occupancy"] = df_merged["max_occupancy"].fillna(2)
df_merged["discount"] = df_merged["discount"].fillna(0.0)

df_merged["combined_features"] = (
    df_merged["roomamenities"].fillna("").astype(str) + "; " +
    df_merged["meal_included"].fillna("").astype(str)
)

vectorizer = CountVectorizer(
    tokenizer=lambda x: [i.strip().rstrip(":") for i in re.split(r"[;]", x) if i.strip().rstrip(":")],
    token_pattern=None,
    lowercase=True
)
room_feature_matrix = vectorizer.fit_transform(df_merged["combined_features"])
feature_names = vectorizer.get_feature_names_out()
available_cities = df_merged["city"].dropna().unique().tolist()

print(f"[4/4] Hybrid System Ready! Total rooms: {len(df_merged):,} | Unique features: {len(feature_names):,}")


def recommend_smart_hotels(
    user_prompt,
    top_n=5,
    weight_content=0.55,
    weight_collab=0.25,
    weight_stars=0.20
):
    parsed = parse_user_prompt_nlp(user_prompt, feature_names, available_cities)
    city = parsed["city"]
    requested_amenities = parsed["extracted_amenities"]
    max_price = parsed["max_price"]
    guests = parsed["guests"]
    wants_breakfast = parsed["wants_breakfast"]

    if wants_breakfast and "free breakfast" not in [a.lower() for a in requested_amenities]:
        requested_amenities.append("free breakfast")

    print("\n" + "=" * 85)
    print(f"User Prompt         : \"{user_prompt}\"")
    print(f"Detected City       : {city if city else 'All Cities'}")
    print(f"Max Nightly Budget  : {f'${max_price:.2f}' if max_price else 'Any'}")
    print(f"Guests              : {guests if guests else 'Any'}")
    print(f"Extracted Features  : {requested_amenities}")
    print("=" * 85)

    mask = pd.Series(True, index=df_merged.index)

    if city:
        mask &= (df_merged["city"].astype(str).str.lower() == city.lower())
    if max_price is not None:
        mask &= (df_merged["room_price"].isna() | (df_merged["room_price"] <= max_price))
    if guests is not None:
        mask &= (df_merged["max_occupancy"] >= guests)

    indices = df_merged[mask].index
    if len(indices) == 0:
        return "No matching hotels/rooms found for your exact filters. Try relaxing your city or budget constraint."

    df_filtered = df_merged.loc[indices].reset_index(drop=True)
    matrix_filtered = room_feature_matrix[indices]

    # 1. Content-Based Similarity Score (Cosine Similarity)
    user_query = "; ".join(requested_amenities)
    user_vector = vectorizer.transform([user_query])
    df_filtered["content_score"] = cosine_similarity(user_vector, matrix_filtered)[0]

    # 2. Normalized Hotel Star Rating (0 to 1)
    df_filtered["normalized_rating"] = pd.to_numeric(df_filtered["starrating"], errors="coerce").fillna(3.0) / 5.0

    # 3. Hybrid Final Score
    df_filtered["final_score"] = (
        (weight_content * df_filtered["content_score"]) +
        (weight_collab * df_filtered["collab_score"].fillna(0.6)) +
        (weight_stars * df_filtered["normalized_rating"])
    )

    recommendations = df_filtered.sort_values(by="final_score", ascending=False).head(top_n)
    display_cols = [
        "hotelname", "city", "roomtype", "starrating",
        "room_price", "currency", "meal_included",
        "content_score", "collab_score", "final_score"
    ]
    return recommendations[display_cols]


# ==============================================================================
# 5. INTERACTIVE EXECUTION IN VS CODE
# ==============================================================================
if __name__ == "__main__":
    default_prompt = "I want a room with air conditioning, free wi-fi, safe box, and breakfast under $300"
    user_input = input("\nEnter your hotel request (or press Enter for default test):\n> ").strip()
    query = user_input if user_input else default_prompt

    results = recommend_smart_hotels(query, top_n=5)

    print("\n--- Top Hybrid Hotel & Room Recommendations ---")
    if isinstance(results, str):
        print(results)
    else:
        print(results.to_string(index=False))
