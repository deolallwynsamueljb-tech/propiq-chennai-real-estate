import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 600
os.makedirs('data', exist_ok=True)

locations = {
    'Adyar':          {'rate': 12000, 'weight': 0.14},
    'Anna Nagar':     {'rate': 11000, 'weight': 0.15},
    'T Nagar':        {'rate': 10500, 'weight': 0.13},
    'Velachery':      {'rate': 8500,  'weight': 0.13},
    'Sholinganallur': {'rate': 8000,  'weight': 0.12},
    'Porur':          {'rate': 7500,  'weight': 0.12},
    'Chromepet':      {'rate': 6500,  'weight': 0.11},
    'Ambattur':       {'rate': 6000,  'weight': 0.10},
}

loc_names   = list(locations.keys())
loc_weights = [locations[l]['weight'] for l in loc_names]
loc_rates   = {l: locations[l]['rate'] for l in loc_names}

furnishing_types  = ['Furnished', 'Semi-Furnished', 'Unfurnished']
furnishing_mult   = {'Furnished': 1.15, 'Semi-Furnished': 1.06, 'Unfurnished': 1.0}
furnishing_probs  = [0.25, 0.40, 0.35]

loc       = np.random.choice(loc_names, n, p=loc_weights)
area      = np.random.randint(600, 2800, n).astype(float)
bedrooms  = np.random.choice([1,2,3,4,5], n, p=[0.08,0.32,0.38,0.17,0.05])
bathrooms = np.clip(bedrooms + np.random.choice([-1,0,1], n, p=[0.1,0.7,0.2]), 1, 5)
floor     = np.random.randint(0, 21, n).astype(float)
age       = np.random.randint(0, 28, n).astype(float)
parking   = np.random.choice([0,1,2], n, p=[0.15,0.55,0.30])
gym       = np.random.choice([0,1], n, p=[0.45,0.55])
pool      = np.random.choice([0,1], n, p=[0.72,0.28])
furn      = np.random.choice(furnishing_types, n, p=furnishing_probs)

prices = []
for i in range(n):
    rate   = loc_rates[loc[i]]
    base   = area[i] * rate
    extras = (bedrooms[i]*180000 + bathrooms[i]*100000 +
              parking[i]*180000 + gym[i]*120000 + pool[i]*250000)
    age_f  = max(0.70, 1 - age[i]*0.015)
    fm     = furnishing_mult[furn[i]]
    price  = (base + extras) * age_f * fm
    price *= np.random.normal(1.0, 0.04)
    prices.append(int(np.clip(price, 5000000, 50000000)))

price_arr = np.array(prices)

# introduce realistic missing values
for col_arr, rate in [(area, 0.05), (age, 0.06), (floor, 0.04)]:
    mask = np.random.random(n) < rate
    col_arr[mask] = np.nan

df = pd.DataFrame({
    'location':      loc,
    'area_sqft':     area,
    'bedrooms':      bedrooms,
    'bathrooms':     bathrooms,
    'floor':         floor,
    'age_years':     age,
    'parking':       parking,
    'gym':           gym,
    'swimming_pool': pool,
    'furnishing':    furn,
    'price':         price_arr,
})

df.to_csv('data/real_estate.csv', index=False)
print(f"Saved {len(df)} rows")
print(f"Price range: ₹{price_arr.min()/1e5:.1f}L – ₹{price_arr.max()/1e5:.1f}L")
print(f"Median price: ₹{np.median(price_arr)/1e5:.1f}L")
print(df.head(3).to_string())