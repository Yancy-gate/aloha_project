import os
import sys
import subprocess
from pathlib import Path

print("=" * 70)
print("清理 data/features 目录")
print("=" * 70)

features_dir = Path('data/features')

# 方法 1: 用 rmdir 命令行彻底删除
if features_dir.exists():
    print(f"\n检测到目录: {features_dir}")
    print("尝试用命令行工具删除...")
    
    try:
        # Windows 用 rd 命令
        cmd = f'rd /s /q "{features_dir}"'
        print(f"执行命令: {cmd}")
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✓ 目录已删除")
        else:
            print(f"⚠ 命令执行失败: {result.stderr}")
            
            # 方法 2: 尝试强制删除
            print("\n尝试强制删除方式...")
            cmd2 = f'rmdir /s /q "{features_dir}" 2>nul || del /q "{features_dir}\\*.*" 2>nul || true'
            subprocess.run(cmd2, shell=True)
            
            if features_dir.exists():
                print(f"⚠ 目录仍然存在，尝试 Python 方式...")
                # 方法 3: 逐个删除文件
                for item in features_dir.rglob('*'):
                    try:
                        if item.is_file():
                            item.unlink()
                            print(f"  删除文件: {item}")
                        elif item.is_dir():
                            item.rmdir()
                            print(f"  删除目录: {item}")
                    except Exception as e:
                        print(f"  ⚠ 无法删除 {item}: {e}")
                
                # 最后删除空目录
                try:
                    features_dir.rmdir()
                    print("✓ 目录已删除")
                except Exception as e:
                    print(f"⚠ 无法删除目录: {e}")
    
    except Exception as e:
        print(f"⚠ 清理失败: {e}")

# 重新创建目录
print("\n重新创建目录...")
features_dir.mkdir(parents=True, exist_ok=True)
print(f"✓ 目录已创建: {features_dir}")

print("\n" + "=" * 70)
print("清理完成！现在可以运行特征提取脚本")
print("=" * 70)