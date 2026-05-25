import os
from pathlib import Path

print("修复 data/features...")

features_path = Path('data/features')

# 如果存在，删除（无论是文件还是目录）
if features_path.exists():
    if features_path.is_file():
        print("✓ 检测到这是一个文件，删除它...")
        os.remove(features_path)
    else:
        print("✓ 这是一个目录，删除它...")
        import shutil
        shutil.rmtree(features_path)

# 创建干净的目录
features_path.mkdir(parents=True, exist_ok=True)
print(f"✓ 目录已创建: {features_path}")
print(f"✓ 是否为目录: {features_path.is_dir()}")