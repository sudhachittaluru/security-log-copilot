import pandas as pd
import random
from datetime import datetime, timedelta
import os

# -------------------- Generate synthetic logs --------------------
users = ["alice", "bob", "charlie", "dave", "eve"]
countries = ["US", "IN", "UK", "CN", "RU"]
actions = ["login_success", "login_failed", "file_access", "password_change"]

data = []
for _ in range(100):  # smaller for testing
    entry = {
        "timestamp": (datetime.now() - timedelta(minutes=random.randint(1, 60*24*30))).isoformat(),
        "user": random.choice(users),
        "action": random.choice(actions),
        "ip": f"192.168.{random.randint(0,255)}.{random.randint(0,255)}",
        "country": random.choice(countries),
        "details": "simulated event"
    }
    data.append(entry)

df = pd.DataFrame(data)

# -------------------- Save CSV in correct folder --------------------
data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(data_dir, exist_ok=True)  # make sure folder exists

csv_path = os.path.join(data_dir, "security_logs.csv")
df.to_csv(csv_path, index=False)
print(f"✅ Generated '{csv_path}' with {len(df)} rows")
