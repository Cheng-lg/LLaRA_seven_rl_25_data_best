import numpy as np
import pandas as pd
import os

# --- 复用 MovielensData 中的标题处理逻辑 ---
def get_mv_title(s):
    sub_list = [", The", ", A", ", An"]
    for sub_s in sub_list:
        if sub_s in s:
            return sub_s[2:] + " " + s.replace(sub_s, "")
    return s

def get_id2name(data_dir):
    movie_id2name = {}
    item_path = os.path.join(data_dir, 'u.item')
    
    if not os.path.exists(item_path):
        print(f"⚠️ Warning: 找不到 {item_path}，无法加载电影标题。将只导出 ID。")
        return None
        
    print(f"Loading movie titles from {item_path}...")
    try:
        with open(item_path, 'r', encoding="ISO-8859-1") as f:
            for l in f.readlines():
                ll = l.strip('\n').split('|')
                # MovieLens 100k 的 ID 从 1 开始，模型通常用 0-based index
                # 所以 index = ID - 1
                idx = int(ll[0]) - 1
                # 去掉年份 (最后的 -7 个字符通常是 " (1995)")
                title_raw = ll[1][:-7] if len(ll[1]) > 7 else ll[1]
                title = get_mv_title(title_raw)
                movie_id2name[idx] = title
    except Exception as e:
        print(f"⚠️ Error reading titles: {e}")
        return None
        
    return movie_id2name

def export_with_titles():
    # 1. 路径配置
    data_dir = '../data/ref/movielens'
    code_path = os.path.join(data_dir, 'item_codes.npy')
    output_csv = 'item_codes_with_titles.csv'
    
    # 2. 加载 Codes
    if not os.path.exists(code_path):
        print(f"❌ Error: 文件 {code_path} 不存在！请先运行 generate_codes.py")
        return

    codes = np.load(code_path) # Shape: [num_items, num_codebooks]
    num_items, num_codebooks = codes.shape
    print(f"✅ Loaded Codes: {num_items} items, {num_codebooks} layers.")

    # 3. 加载 Titles
    id2name = get_id2name(data_dir)
    
    # 4. 构造 DataFrame
    data_rows = []
    for idx in range(num_items):
        # 获取各层 Code
        row = {'Item_ID': idx}
        for k in range(num_codebooks):
            row[f'Code_L{k+1}'] = codes[idx, k]
            
        # 获取标题
        if id2name and idx in id2name:
            row['Movie_Title'] = id2name[idx]
        elif idx == 1682: # 假设 1682 是 padding
            row['Movie_Title'] = "<PAD>"
        else:
            row['Movie_Title'] = "Unknown"
            
        data_rows.append(row)

    # 调整列顺序: ID, Title, Code1, Code2...
    cols = ['Item_ID', 'Movie_Title'] + [f'Code_L{i+1}' for i in range(num_codebooks)]
    df = pd.DataFrame(data_rows, columns=cols)
    
    # 5. 保存
    df.to_csv(output_csv, index=False)
    print(f"\n💾 结果已保存至: {output_csv}")
    print("   (你可以下载这个文件，用 Excel 打开，对 Code 列进行排序或筛选)")
    
    # 6. 简单的重码分析 (Collision Analysis)
    print("\n🔍 Duplicate Code Analysis (Items sharing the exact same codes):")
    # 把所有 Code 列组合起来看是否重复
    code_cols = [c for c in df.columns if 'Code' in c]
    duplicates = df[df.duplicated(subset=code_cols, keep=False)]
    
    if not duplicates.empty:
        print(f"⚠️  Found {len(duplicates)} items sharing codes with others!")
        print("   Sample of colliding items:")
        # 打印前几组冲突
        dup_groups = duplicates.groupby(code_cols)
        count = 0
        for codes_tuple, group in dup_groups:
            if len(group) > 1:
                print(f"   Codes {codes_tuple} -> Shared by: {group['Movie_Title'].tolist()}")
                count += 1
                if count >= 5: break
        print("   ... (Check CSV for full list)")
    else:
        print("✅ No items share the exact same code combination. (Perfect separation)")

if __name__ == "__main__":
    export_with_titles()
