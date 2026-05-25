# 创建 diagnose.py
import os
from pathlib import Path

print("=" * 70)
print("诊断 data/features 目录")
print("=" * 70)

features_dir = Path('data/features')

if features_dir.exists():
    print(f"\n✓ 目录存在: {features_dir}")
    print(f"  绝对路径: {features_dir.absolute()}")
    print(f"  是否为目录: {features_dir.is_dir()}")
    
    try:
        # 列出目录内容
        print(f"\n目录内容:")
        items = list(features_dir.iterdir())
        if items:
            for item in items:
                print(f"  - {item.name} (目录: {item.is_dir()})")
        else:
            print("  (目录为空)")
    except PermissionError as e:
        print(f"  ⚠ 权限不足: {e}")
    except Exception as e:
        print(f"  ⚠ 无法列出内容: {e}")
    
    # 检查文件权限
    try:
        print(f"\n权限检查:")
        print(f"  可读: {os.access(features_dir, os.R_OK)}")
        print(f"  可写: {os.access(features_dir, os.W_OK)}")
        print(f"  可执行: {os.access(features_dir, os.X_OK)}")
    except Exception as e:
        print(f"  ⚠ 权限检查失败: {e}")
else:
    print(f"\n✗ 目录不存在: {features_dir}")