import os
import shutil
import datetime

def cleanup_snapshots(days=7):
    folder = "snapshots"
    if not os.path.exists(folder):
        return  # ✅ Skip cleanup if folder doesn't exist

    cutoff = datetime.datetime.now() - datetime.timedelta(days=days)

    for subfolder in os.listdir(folder):
        subfolder_path = os.path.join(folder, subfolder)
        if os.path.isdir(subfolder_path):
            folder_time = datetime.datetime.fromtimestamp(os.path.getmtime(subfolder_path))
            if folder_time < cutoff:
                shutil.rmtree(subfolder_path)
