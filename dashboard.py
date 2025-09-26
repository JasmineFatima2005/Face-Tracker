import sqlite3
import pandas as pd
from tabulate import tabulate

def load_logs(db_path="database/visitors.db"):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM logs ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def show_summary():
    df = load_logs()

    print("\n📊 Visitor Summary")
    print(f"Total Unique Visitors: {df['visitor_id'].nunique()}")
    print(f"Total Entries: {len(df[df['event'] == 'entry'])}")
    print(f"Total Exits: {len(df[df['event'] == 'exit'])}")

    print("\n🕒 Recent Activity:")
    print(tabulate(df.head(10)[['visitor_id', 'event', 'timestamp', 'image_path']], headers='keys', tablefmt='pretty'))

if __name__ == "__main__":
    show_summary()