import os
import re
import sys
import subprocess

# Auto-launch Streamlit if the user clicks "Run Python File" directly in VS Code
if __name__ == "__main__" and os.environ.get("HOTEL_APP_RUNNING") != "1":
    env = os.environ.copy()
    env["HOTEL_APP_RUNNING"] = "1"
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)], env=env)
    sys.exit(0)

import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

# ==============================================================================
# PAGE CONFIGURATION & STRICT LTR STYLING (FIXES REVERSED SLIDERS & NUMBERS)
# ==============================================================================
st.set_page_config(
    page_title="Smart Hotel Recommender",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Force the parent document root to LTR so Arabic Windows/Browser does not flip sliders or number inputs
components.html(
    """
    <script>
        try {
            window.parent.document.documentElement.setAttribute('dir', 'ltr');
            window.parent.document.body.setAttribute('dir', 'ltr');
            window.parent.document.documentElement.style.direction = 'ltr';
            window.parent.document.body.style.direction = 'ltr';
        } catch (e) {}
    </script>
    """,
    height=0,
    width=0
)

st.markdown("""
<style>
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stSidebar"],
    [data-testid="stSidebarContent"],
    [data-baseweb="slider"],
    [data-baseweb="input"],
    [data-baseweb="select"],
    [data-testid="stNumberInput"],
    [data-testid="stSlider"],
    [data-testid="stMetricValue"] {
        direction: ltr !important;
        text-align: left !important;
    }
    [data-testid="stNumberInput"] input {
        direction: ltr !important;
        text-align: left !important;
        padding-left: 12px !important;
    }
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        direction: ltr;
        text-align: left;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }
    .hotel-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #2563eb;
        border-radius: 12px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        direction: ltr;
        text-align: left;
    }
    .badge-rating {
        display: inline-block;
        background-color: #fefce8;
        color: #854d0e;
        border: 1px solid #fde047;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 2px 10px;
        border-radius: 999px;
        margin-left: 8px;
        direction: ltr;
    }
    .badge-discount {
        display: inline-block;
        background-color: #fef2f2;
        color: #dc2626;
        border: 1px solid #fecaca;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 2px 10px;
        border-radius: 999px;
        margin-left: 8px;
        direction: ltr;
    }
    .badge-meal {
        display: inline-block;
        background-color: #ecfdf5;
        color: #059669;
        border: 1px solid #a7f3d0;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 2px 10px;
        border-radius: 999px;
        margin-left: 6px;
    }
    .badge-room {
        display: inline-block;
        background-color: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 2px 10px;
        border-radius: 999px;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 1. CACHED DATA LOADER & HYBRID MODEL BUILDER
# ==============================================================================
def find_file(candidates):
    search_dirs = [BASE_DIR, os.getcwd()]
    for folder in search_dirs:
        for name in candidates:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return path
    raise FileNotFoundError(f"Missing dataset files in {BASE_DIR} or {os.getcwd()}: {candidates}")


@st.cache_resource(show_spinner="Loading datasets and building Hybrid AI Engine...")
def initialize_hybrid_engine():
    details_path = find_file(["Hotel_details_clean.csv", "Hotel_details_clean_2.csv"])
    rooms_path = find_file(["Hotel_Room_attributes_clean.csv", "Hotel_Room_attributes_clean_2.csv"])
    prices_path = find_file(["hotels_RoomPrice_clean.csv", "hotels_RoomPrice_clean2.csv"])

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

    # Collaborative Filtering (KNN on standardized hotel attributes)
    df_h = df_details.drop_duplicates(subset=["hotelid"]).reset_index(drop=True).copy()
    candidate_cols = [
        "starrating", "cleanliness", "comfort", "facilities",
        "staff", "location", "value", "latitude", "longitude"
    ]
    feature_cols = [c for c in candidate_cols if c in df_h.columns]

    if len(df_h) > 1 and len(feature_cols) > 0:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(df_h[feature_cols].fillna(0))
        normed = normalize(scaled)
        n_neighbors = min(6, len(df_h))
        knn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", algorithm="kd_tree")
        knn.fit(normed)
        _, indices = knn.kneighbors(normed)
        ratings = pd.to_numeric(df_h["starrating"], errors="coerce").fillna(3.0).values
        df_h["collab_score"] = ratings[indices[:, 1:]].mean(axis=1) / 5.0
    else:
        df_h["collab_score"] = pd.to_numeric(df_h.get("starrating", 3.0), errors="coerce").fillna(3.0) / 5.0

    df_collab = df_h[["hotelid", "collab_score"]]

    # Aggregate Room Prices, Meal Inclusion & Discount Badges
    df_prices["roomtype_clean"] = df_prices["roomtype"].astype(str).str.strip().str.lower()
    agg_dict = {
        "room_price": ("onsiterate", "median"),
        "currency": ("currency", "first"),
        "max_occupancy": ("maxoccupancy", "max"),
        "discount": ("discount", "max"),
        "meal_included": ("mealinclusiontype", lambda s: next((x for x in s if str(x).lower() not in ["unknown", "nan", "none"]), "Room Only"))
    }
    if "ispromo" in df_prices.columns:
        agg_dict["is_promo"] = ("ispromo", lambda s: "Y" if any(str(x).strip().upper() == "Y" for x in s) else "N")

    price_summary = (
        df_prices.dropna(subset=["hotelcode", "onsiterate"])
        .groupby(["hotelcode", "roomtype_clean"], as_index=False)
        .agg(**agg_dict)
    )
    if "is_promo" not in price_summary.columns:
        price_summary["is_promo"] = pd.Series(
            np.where(price_summary["discount"].fillna(0) > 0, "Y", "N"),
            index=price_summary.index
        )

    # LEFT JOIN from df_details so ALL 25,543 cities and 106,193 hotels are searchable
    detail_cols = ["hotelid", "hotelname", "city", "country", "starrating"]
    if "curr" in df_details.columns:
        detail_cols.append("curr")

    df_details_unique = df_details[detail_cols].drop_duplicates(subset=["hotelid"]).copy()
    df_rooms_valid = df_rooms.dropna(subset=["hotelcode"]).copy()

    df_merged = pd.merge(
        df_details_unique,
        df_rooms_valid,
        left_on="hotelid",
        right_on="hotelcode",
        how="left"
    )
    df_merged["hotelcode"] = df_merged["hotelcode"].fillna(df_merged["hotelid"])
    df_merged["roomtype"] = df_merged["roomtype"].fillna("Standard Room")
    df_merged["roomamenities"] = df_merged["roomamenities"].fillna("Air conditioning; Free Wi-Fi in all rooms!")

    df_merged = pd.merge(df_merged, df_collab, on="hotelid", how="left")
    df_merged["roomtype_clean"] = df_merged["roomtype"].astype(str).str.strip().str.lower()
    df_merged = pd.merge(df_merged, price_summary, on=["hotelcode", "roomtype_clean"], how="left")

    hotel_avg_price = (
        df_prices.dropna(subset=["hotelcode", "onsiterate"])
        .groupby("hotelcode", as_index=False)
        .agg(
            hotel_median_price=("onsiterate", "median"),
            hotel_currency=("currency", "first"),
            hotel_max_discount=("discount", "max")
        )
    )
    df_merged = pd.merge(df_merged, hotel_avg_price, on="hotelcode", how="left")
    df_merged["room_price"] = df_merged["room_price"].fillna(df_merged["hotel_median_price"])

    default_curr = df_merged["curr"] if "curr" in df_merged.columns else "USD"
    df_merged["currency"] = df_merged["currency"].fillna(df_merged["hotel_currency"]).fillna(default_curr).fillna("USD")
    df_merged["meal_included"] = df_merged["meal_included"].fillna("Room Only")
    df_merged["max_occupancy"] = df_merged["max_occupancy"].fillna(2)
    df_merged["discount"] = df_merged["discount"].fillna(df_merged["hotel_max_discount"]).fillna(0.0)

    promo_fallback = pd.Series(
        np.where(df_merged["discount"] > 0, "Y", "N"),
        index=df_merged.index
    )
    df_merged["is_promo"] = df_merged["is_promo"].fillna(promo_fallback)

    df_merged = df_merged.drop_duplicates(subset=["hotelid", "roomtype_clean"]).reset_index(drop=True)

    df_merged["combined_features"] = (
        df_merged["roomamenities"].fillna("").astype(str) + "; " +
        df_merged["meal_included"].fillna("").astype(str) + "; " +
        df_merged["roomtype"].fillna("").astype(str)
    )

    vectorizer = CountVectorizer(
        tokenizer=lambda x: [i.strip().rstrip(":") for i in re.split(r"[;]", x) if i.strip().rstrip(":")],
        token_pattern=None,
        lowercase=True
    )
    room_feature_matrix = vectorizer.fit_transform(df_merged["combined_features"])
    feature_names = vectorizer.get_feature_names_out()

    sorted_cities = (
        df_merged["city"].dropna().astype(str).str.strip()
        .loc[lambda s: (s != "") & (s.str.lower() != "unknown") & (s.str.lower() != "nan")]
        .value_counts().index.tolist()
    )
    sorted_countries = (
        df_merged["country"].dropna().astype(str).str.strip()
        .loc[lambda s: (s != "") & (s.str.lower() != "unknown") & (s.str.lower() != "nan")]
        .value_counts().index.tolist()
    )

    return df_merged, vectorizer, room_feature_matrix, feature_names, sorted_cities, sorted_countries


# ==============================================================================
# 2. NLP PROMPT PARSER
# ==============================================================================
ARABIC_MAP = {
    "لندن": "london", "باريس": "paris", "روما": "rome", "مدريد": "madrid",
    "برلين": "berlin", "فيينا": "vienna", "امستردام": "amsterdam", "أمستردام": "amsterdam",
    "برشلونة": "barcelona", "ميلان": "milan", "ميلانو": "milan", "ميونخ": "munich",
    "اثينا": "athens", "أثينا": "athens", "براغ": "prague", "بودابست": "budapest",
    "دبلن": "dublin", "لشبونة": "lisbon", "مانشستر": "manchester", "ادنبرة": "edinburgh",
    "إدنبرة": "edinburgh", "برمنغهام": "birmingham", "جلاسكو": "glasgow", "غلاسكو": "glasgow",
    "ليفربول": "liverpool", "كامبريدج": "cambridge", "اكسفورد": "oxford", "أكسفورد": "oxford",
    "فلورنسا": "florence", "البندقية": "venice", "فينيسيا": "venice", "نابولي": "naples",
    "بروكسل": "brussels", "هامبورغ": "hamburg", "فرانكفورت": "frankfurt", "نيس": "nice",
    "ليون": "lyon", "مارسيليا": "marseille", "زيورخ": "zurich", "جنيف": "geneva",
    "وارسو": "warsaw", "كراكوف": "krakow", "اوسلو": "oslo", "ستوكهولم": "stockholm",
    "كوبنهاغن": "copenhagen", "هلسنكي": "helsinki", "بورتو": "porto", "إشبيلية": "seville",
    "اشبيلية": "seville", "فالنسيا": "valencia", "ملقا": "malaga", "زغرب": "zagreb",
    "دوبروفنيك": "dubrovnik", "فرنسا": "france", "ايطاليا": "italy", "إيطاليا": "italy",
    "بريطانيا": "united kingdom", "المانيا": "germany", "ألمانيا": "germany",
    "اسبانيا": "spain", "إسبانيا": "spain", "اليونان": "greece", "النمسا": "austria",
    "هولندا": "netherlands", "بلجيكا": "belgium", "سويسرا": "switzerland",
    "البرتغال": "portugal", "بولندا": "poland", "كرواتيا": "croatia",
    "مفردة": "single", "سنجل": "single", "مزدوجة": "double", "دبل": "double",
    "توأم": "twin", "توين": "twin", "ثلاثية": "triple", "عائلية": "family",
    "جناح": "suite", "سويت": "suite", "ديلوكس": "deluxe", "ستوديو": "studio",
    "فطور": "breakfast", "إفطار": "breakfast", "افطار": "breakfast",
    "تكييف": "air conditioning", "مكيف": "air conditioning",
    "واي فاي": "wi-fi", "انترنت": "wi-fi", "خزنة": "safe box", "مسبح": "pool"
}

AMBIGUOUS_CITY_WORDS = {"nice", "best", "spa", "box", "bar", "bath", "split", "deal", "rye", "ham"}

ROOM_TYPE_KEYWORDS = [
    "single", "double", "twin", "triple", "quadruple", "family",
    "suite", "deluxe", "superior", "standard", "executive",
    "junior suite", "studio", "apartment", "villa", "vacation home"
]


def normalize_prompt(text):
    t = text.lower()
    for ar, en in ARABIC_MAP.items():
        if ar in t:
            t = t.replace(ar, f" {en} ")
    t = re.sub(r"\buk\b", "united kingdom", t)
    return t


def parse_user_prompt_nlp(user_prompt, available_features, sorted_cities, sorted_countries):
    prompt_lower = normalize_prompt(user_prompt)
    city_lookup = {c.lower(): c for c in sorted_cities}
    country_lookup = {cn.lower(): cn for cn in sorted_countries}

    detected_city = None
    unmatched_location_hint = None

    prep_match = re.search(
        r"\b(?:in|at|to)\s+([a-z0-9][a-z0-9\s\-\.\']{1,30}?)(?=\s+(?:with|for|under|below|max|near|that|which|having|room|rooms|hotel|hotels)\b|[,.!?]|$)",
        prompt_lower
    )
    if prep_match:
        candidate_loc = prep_match.group(1).strip()
        if candidate_loc in city_lookup:
            detected_city = city_lookup[candidate_loc]
        else:
            for c_low, c_orig in city_lookup.items():
                if candidate_loc in c_low and len(candidate_loc) >= 4:
                    detected_city = c_orig
                    break
        if not detected_city and candidate_loc not in country_lookup:
            unmatched_location_hint = candidate_loc.title()

    if not detected_city:
        for c in sorted_cities:
            c_low = c.lower()
            if c_low in AMBIGUOUS_CITY_WORDS or len(c_low) < 3:
                continue
            if re.search(rf"\b{re.escape(c_low)}\b", prompt_lower):
                detected_city = c
                unmatched_location_hint = None
                break

    detected_country = None
    for cn in sorted_countries:
        if re.search(rf"\b{re.escape(cn.lower())}\b", prompt_lower):
            detected_country = cn
            unmatched_location_hint = None
            break

    detected_room_types = []
    for rt in ROOM_TYPE_KEYWORDS:
        if re.search(rf"\b{re.escape(rt)}\b", prompt_lower):
            detected_room_types.append(rt)

    tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", prompt_lower))
    loc_tokens = set()
    if detected_city:
        loc_tokens.update(re.findall(r"[a-z0-9]+", detected_city.lower()))
    if detected_country:
        loc_tokens.update(re.findall(r"[a-z0-9]+", detected_country.lower()))

    stop_words = {
        "with", "rooms", "room", "hotel", "hotels", "want", "looking", "need",
        "please", "have", "that", "from", "free", "access", "service", "all",
        "under", "below", "less", "than", "budget", "night", "guests", "people",
        "nice", "good", "best"
    } | set(ROOM_TYPE_KEYWORDS) | loc_tokens
    keywords = [w for w in tokens if len(w) > 3 and w not in stop_words]

    matched_amenities = [
        feat for feat in available_features
        if any(re.search(rf"\b{re.escape(kw)}\b", feat.lower()) for kw in keywords)
    ]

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
        "country": detected_country,
        "unmatched_location": unmatched_location_hint,
        "room_types": detected_room_types,
        "extracted_amenities": matched_amenities,
        "max_price": max_price,
        "guests": guests,
        "wants_breakfast": wants_breakfast
    }


# ==============================================================================
# 3. STREAMLIT WEB INTERFACE
# ==============================================================================
st.markdown(
    '<div class="main-header">'
    '<h1>🏨 Hybrid Hotel &amp; Room Recommendation System</h1>'
    '<p>AI-Powered Conversational Search combining NLP Constraint Extraction, Content-Based Filtering, Collaborative KNN &amp; Dynamic Pricing</p>'
    '</div>',
    unsafe_allow_html=True
)

df_merged, vectorizer, room_feature_matrix, feature_names, sorted_cities, sorted_countries = initialize_hybrid_engine()

# Quick sample prompts state
if "prompt_text" not in st.session_state:
    st.session_state.prompt_text = "I want a double room in Paris with air conditioning and free wi-fi"

def set_sample(text):
    st.session_state.prompt_text = text

# Sidebar Controls (ALL cities included & searchable)
with st.sidebar:
    st.header("⚙️ Filters & Hybrid Weights")
    st.caption(f"Search across {len(sorted_cities):,} cities & {df_merged['hotelid'].nunique():,} hotels:")

    city_override = st.selectbox(
        "City Filter (Type to search any city)",
        ["Auto-Detect from Prompt"] + sorted_cities
    )
    room_override = st.selectbox(
        "Room Type (Optional)",
        ["Auto-Detect from Prompt", "Double", "Deluxe", "Suite", "Single", "Twin", "Family", "Superior", "Studio", "Standard"]
    )
    budget_override = st.number_input("Max Nightly Price ($)", min_value=0, max_value=5000, value=0, step=25, help="0 = Auto-detect or No limit")
    min_stars = st.slider("Minimum Star Rating (1 to 5)", min_value=1, max_value=5, value=1)
    promo_only = st.checkbox("🔥 Discount / Promo Deals Only", value=False)
    top_n = st.slider("Number of Recommendations", min_value=3, max_value=15, value=5)

    st.divider()
    st.subheader("🧠 Hybrid Score Weights")
    w_content = st.slider("Content Similarity (Amenities)", 0.0, 1.0, 0.55, 0.05)
    w_collab = st.slider("Collaborative Filtering (KNN)", 0.0, 1.0, 0.25, 0.05)
    w_stars = st.slider("Hotel Star Rating", 0.0, 1.0, 0.20, 0.05)

# Main Search Bar & Quick Examples
user_prompt = st.text_input(
    "💬 Describe your ideal hotel room (English or Arabic):",
    key="prompt_text",
    placeholder="e.g., I want a deluxe room in London with safe box and breakfast under $250"
)

q_col1, q_col2, q_col3, q_col4 = st.columns(4)
with q_col1:
    st.button("🇫🇷 Paris Double + Wi-Fi", on_click=set_sample, args=("I want a double room in Paris with air conditioning and free wi-fi",), use_container_width=True)
with q_col2:
    st.button("🇬🇧 London Deluxe < $250", on_click=set_sample, args=("I want a deluxe room in London with safe box under $250",), use_container_width=True)
with q_col3:
    st.button("🇮🇹 Rome Luxury Suite", on_click=set_sample, args=("I want a suite in Rome with breakfast",), use_container_width=True)
with q_col4:
    st.button("🇪🇸 Barcelona Pool & AC", on_click=set_sample, args=("I want a room in Barcelona with pool and air conditioning",), use_container_width=True)

# Parse Prompt & Apply Overrides
parsed = parse_user_prompt_nlp(user_prompt, feature_names, sorted_cities, sorted_countries)

active_city = parsed["city"] if city_override == "Auto-Detect from Prompt" else city_override
active_country = parsed["country"] if city_override == "Auto-Detect from Prompt" else None
active_room_types = parsed["room_types"] if room_override == "Auto-Detect from Prompt" else [room_override.lower()]
active_budget = parsed["max_price"] if budget_override == 0 else float(budget_override)
requested_amenities = list(parsed["extracted_amenities"])

if parsed["wants_breakfast"] and "free breakfast" not in [a.lower() for a in requested_amenities]:
    requested_amenities.append("free breakfast")

# Display NLP Extraction Summary Pills
st.markdown("#### 🔍 Extracted Search Parameters")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Destination City", active_city if active_city else (active_country if active_country else "All Cities"))
m2.metric("Room Type", ", ".join([r.title() for r in active_room_types]) if active_room_types else "Any Room")
m3.metric("Max Budget", f"${active_budget:.0f} / night" if active_budget else "No Limit")
m4.metric("Matched Features", f"{len(requested_amenities)} amenities")

if parsed["unmatched_location"] and not active_city and not active_country and city_override == "Auto-Detect from Prompt":
    st.warning(
        f"⚠️ **'{parsed['unmatched_location']}'** was not found in the dataset. "
        f"Select any of the **{len(sorted_cities):,}** available cities from the sidebar dropdown, or try: **{', '.join(sorted_cities[:10])}**."
    )
else:
    base_mask = pd.Series(True, index=df_merged.index)

    if active_city:
        base_mask &= (df_merged["city"].astype(str).str.strip().str.lower() == active_city.lower())
    if active_country:
        base_mask &= (df_merged["country"].astype(str).str.strip().str.lower() == active_country.lower())
    if active_budget is not None:
        base_mask &= (df_merged["room_price"].isna() | (df_merged["room_price"] <= active_budget))
    if parsed["guests"] is not None:
        base_mask &= (df_merged["max_occupancy"] >= parsed["guests"])
    if min_stars > 1:
        base_mask &= (pd.to_numeric(df_merged["starrating"], errors="coerce").fillna(0) >= min_stars)
    if promo_only:
        base_mask &= ((df_merged["is_promo"] == "Y") | (df_merged["discount"] > 0))

    mask = base_mask.copy()
    if active_room_types:
        rt_pattern = "|".join(re.escape(rt) for rt in active_room_types)
        mask &= df_merged["roomtype_clean"].str.contains(rt_pattern, regex=True, na=False)

    indices = df_merged[mask].index

    # Smart fallback: if the selected city exists under base filters, relax only the room-type filter
    if len(indices) == 0 and active_room_types and base_mask.any():
        indices = df_merged[base_mask].index
        st.info(
            f"Showing all available rooms in **{active_city or active_country}** "
            f"(no exact '{', '.join(active_room_types)}' room label listed for these hotels)."
        )

    if len(indices) == 0:
        st.info("No exact rooms matched all your selected filters. Try relaxing the budget, star rating, or promo filter.")
    else:
        df_filtered = df_merged.loc[indices].reset_index(drop=True)
        matrix_filtered = room_feature_matrix[indices]

        search_terms = requested_amenities + active_room_types
        if not search_terms:
            search_terms = ["air conditioning", "free wi-fi in all rooms!"]

        user_query = "; ".join(search_terms)
        user_vector = vectorizer.transform([user_query])
        df_filtered["content_score"] = cosine_similarity(user_vector, matrix_filtered)[0]
        df_filtered["normalized_rating"] = pd.to_numeric(df_filtered["starrating"], errors="coerce").fillna(3.0) / 5.0

        total_w = max(w_content + w_collab + w_stars, 1e-6)
        df_filtered["final_score"] = (
            ((w_content / total_w) * df_filtered["content_score"]) +
            ((w_collab / total_w) * df_filtered["collab_score"].fillna(0.6)) +
            ((w_stars / total_w) * df_filtered["normalized_rating"])
        )

        recommendations = df_filtered.sort_values(by="final_score", ascending=False).head(top_n)

        tab_cards, tab_table = st.tabs([f"🏨 Top {len(recommendations)} Hotel Cards", "📊 Full Comparison Table"])

        with tab_cards:
            for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
                stars_val = float(row["starrating"]) if pd.notna(row["starrating"]) else 3.0
                stars_int = int(round(stars_val))
                stars_str = "⭐" * max(1, min(5, stars_int))

                price_str = (
                    f"{row['room_price']:.2f} {row['currency']} / night"
                    if pd.notna(row["room_price"])
                    else "Rate Available on Request"
                )

                discount_badge = ""
                if pd.notna(row["discount"]) and float(row["discount"]) > 0:
                    discount_badge = f'<span class="badge-discount">🔥 Save {float(row["discount"]):.2f} {row["currency"]}</span>'
                elif str(row.get("is_promo", "N")).upper() == "Y":
                    discount_badge = '<span class="badge-discount">🏷️ Special Promo</span>'

                meal_str = str(row["meal_included"])
                meal_badge = f'<span class="badge-meal">🍽️ {meal_str}</span>'

                clean_amenities = " • ".join([a.strip().rstrip(":") for a in str(row["roomamenities"]).split(";") if a.strip().rstrip(":")])
                amenities_preview = clean_amenities[:160] + ("..." if len(clean_amenities) > 160 else "")

                # Compact single-line HTML prevents Markdown from ever rendering indented lines as code blocks
                card_html = (
                    f'<div class="hotel-card" dir="ltr">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">'
                    f'<div>'
                    f'<span style="font-size:1.15rem; font-weight:700; color:#0f172a;">#{rank} {row["hotelname"]}</span>'
                    f'<span class="badge-rating">{stars_str} {stars_val:.1f} / 5</span>'
                    f'{discount_badge}'
                    f'</div>'
                    f'<div style="font-size:1.1rem; font-weight:700; color:#1d4ed8;">{price_str}</div>'
                    f'</div>'
                    f'<div style="color:#475569; font-size:0.9rem; margin-top:6px;">'
                    f'📍 <b>{row["city"]}</b>, {row["country"]} &nbsp;|&nbsp; '
                    f'<span class="badge-room">🛏️ {row["roomtype"]}</span> {meal_badge}'
                    f'</div>'
                    f'<div style="color:#64748b; font-size:0.84rem; margin-top:8px;">'
                    f'<b>Amenities:</b> {amenities_preview}'
                    f'</div>'
                    f'<div style="margin-top:8px; font-size:0.85rem; color:#1e293b;">'
                    f'🎯 <b>Hybrid Score:</b> {row["final_score"]:.3f} &nbsp;•&nbsp; '
                    f'<b>Content Match:</b> {row["content_score"]*100:.1f}% &nbsp;•&nbsp; '
                    f'<b>KNN Collab Score:</b> {row["collab_score"]*100:.1f}%'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

        with tab_table:
            display_cols = [
                "hotelname", "city", "country", "roomtype", "starrating",
                "room_price", "currency", "discount", "meal_included",
                "content_score", "collab_score", "final_score"
            ]
            st.dataframe(recommendations[display_cols], use_container_width=True, hide_index=True)
